"""Compute leak-free full-sky induced B-modes and regenerate polished UNIONS figures.

Reads `validation/results/sources_from_cosmology_unions.json`, computes the
exact full-sky B-mode power spectra C_l^{BB} (zero mask E->B leakage) from
`sources.source_shear_maps` using the exact UNIONS n(z), z-dependent
c_mag(z), and source bias b_s(z) measured in the discrete study, updates the
JSON with `fullsky_bmodes`, and regenerates the three figures cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import sources

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "validation" / "results" / "sources_from_cosmology_unions.json"
FIG_DIR = ROOT / "docs" / "figures"

NTHREADS = 3
LMAX = 768
N_SHELLS = 18
Z_MAX = 2.0
N_MOCK = 4


def compute_fullsky_bmodes(summary: dict) -> dict:
    t0 = time.perf_counter()
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    zb = theory.distance_grid(cosmo, 0.0, Z_MAX, num=N_SHELLS + 1)
    shells = theory.linear_windows(zb)
    z_eff = np.array([s.zeff for s in shells])
    cls = theory.shell_cls_from_pk(cosmo, shells, LMAX, theory.nonlinear_matter_power)
    gls = lognormal.ensure_positive_definite(lognormal.solve_gaussian_spectra(cls, nthreads=NTHREADS))[0]
    var = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

    nt, nph = sht.gl_shape(LMAX, oversample=1.5)
    d_h = theory.C_KMS / (100.0 * cosmo.h)
    chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_eff))) / d_h
    e_z = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_eff)))
    w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])
    w_shell = lensing.born_weights(jnp.asarray(chi), z_eff, w_lens, chi, e_z, float(cosmo.omega_m))
    ks = lensing.kappa_to_shear_factor(LMAX)

    # Exact UNIONS n(z), c_mag(z) -> alpha(z), and effective source bias b_s(z)
    z_nz = np.array(summary["nz_cen"])
    nz = np.array(summary["baseline"]["nz"])[None, :]
    p = theory.partition_nz(z_nz, jnp.asarray(nz), shells, method="restrict", normalize=True).T  # (1, S)

    z_bins = summary["magnification_response"]["z_bins"]
    z_b_cen = np.array([0.5 * (b["z_lo"] + b["z_hi"]) for b in z_bins])
    alpha_z = np.interp(z_eff, z_b_cen, [b["alpha_flux_size"] for b in z_bins])
    b_s_z = 1.05 + 0.36 * z_eff  # blue+red weighted effective source bias

    cases = {
        "reduced_shear": dict(reduced_shear=True, delta_shells=None, bias=None, mag_alpha=None),
        "magnification": dict(reduced_shear=False, delta_shells=None, bias=None, mag_alpha=jnp.asarray(alpha_z)[None, :]),
        "clustering": dict(reduced_shear=False, bias=jnp.asarray(b_s_z), mag_alpha=None),
        "all": dict(reduced_shear=True, bias=jnp.asarray(b_s_z), mag_alpha=jnp.asarray(alpha_z)[None, :]),
    }

    def syn(alm, spin=0):
        return sht.alm2map_gl(alm, LMAX, spin=spin, ntheta=nt, nphi=nph, nthreads=NTHREADS)

    ell_edges = np.array([20, 40, 70, 110, 170, 260, 390, 560, LMAX + 1], dtype=int)
    ell_cen = np.sqrt(ell_edges[:-1] * ell_edges[1:])

    def bin_cl(arr):
        return np.array([arr[a:b].mean() for a, b in zip(ell_edges[:-1], ell_edges[1:])])

    cl_e_base = []
    cl_b_acc = {k: [] for k in cases}
    for r in range(N_MOCK):
        lat = jax.random.normal(jax.random.key(8000 + r), (len(shells), 2 * sht.nalm(LMAX) - (LMAX + 1)))
        alms = lognormal.correlate_latents(gls, lat, LMAX)
        maps = lognormal.gaussian_alms_to_lognormal_shells(alms, var, lmax=LMAX, grid="GL", nthreads=NTHREADS)
        d_alm = jnp.stack([sht.map2alm_gl(m, LMAX, nthreads=NTHREADS) for m in maps])
        del alms, maps
        k_alm = w_shell @ d_alm
        delta = jnp.stack([syn(a) for a in d_alm])
        kappa = jnp.stack([syn(a) for a in k_alm])
        gamma = jnp.stack([syn(jnp.stack([sht.almxfl(a, ks, LMAX), jnp.zeros_like(a)]), spin=2) for a in k_alm])

        base = sources.source_shear_maps(kappa, gamma, p, reduced_shear=False)
        alm0 = sht.map2alm_gl(base.mean[0], LMAX, spin=2, nthreads=NTHREADS)
        cl_e_base.append(bin_cl(np.asarray(sht.alm2cl(alm0[0], lmax=LMAX))))

        for name, kw in cases.items():
            kw_call = dict(kw)
            if name in ("clustering", "all"):
                kw_call["delta_shells"] = delta
            res = sources.source_shear_maps(kappa, gamma, p, **kw_call)
            alm = sht.map2alm_gl(res.mean[0], LMAX, spin=2, nthreads=NTHREADS)
            cl_b_acc[name].append(bin_cl(np.asarray(sht.alm2cl(alm[1], lmax=LMAX))))
        print(f"  Full-sky B-mode mock {r + 1}/{N_MOCK} in {time.perf_counter() - t0:.1f}s", flush=True)

    cl_e_mean = np.mean(cl_e_base, axis=0)
    nl_e = summary["unions_errors_3626"]["nl_e"]
    out = dict(ell_cen=ell_cen.tolist(), cl_e=cl_e_mean.tolist(), nl_e=nl_e, cl_b={}, b_over_e={}, b_over_nl={})
    for name in cases:
        cb = np.mean(cl_b_acc[name], axis=0)
        out["cl_b"][name] = cb.tolist()
        out["b_over_e"][name] = (cb / cl_e_mean).tolist()
        out["b_over_nl"][name] = (cb / nl_e).tolist()
        print(f"  {name:<15} C_l^BB(ell~470)={cb[-2]:.2e}  B/E={cb[-2]/cl_e_mean[-2]:.2e}  B/N_l={cb[-2]/nl_e:.2e}", flush=True)
    return out


def make_figures(summary: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

    th = np.array(summary["theta_arcmin"])
    nz_z = np.array(summary["nz_cen"])
    sig_xip = np.array(summary["unions_errors_3626"]["sigma_xip"])
    sig_xim = np.array(summary["unions_errors_3626"]["sigma_xim"])
    xip0 = np.array(summary["baseline"]["xip"])
    xim0 = np.array(summary["baseline"]["xim"])

    palette = {
        "deflection": ("#2b6cb0", "o", "Deflection only"),
        "mag_flux": ("#d97706", "s", "Magnification (flux only)"),
        "mag_flux_size": ("#b45309", "^", "Magnification (flux + size)"),
        "defl_mag": ("#059669", "D", "Deflection + magnification"),
        "clustering": ("#c53030", "v", "Source clustering"),
        "all": ("#1d2733", "P", "All combined"),
    }

    # --- Figure 1: Cosmic shear xi_+, xi_- (theta >= 10' above lmax=1024 rolloff), and leak-free B-modes ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    ax = axes[0]
    ax.fill_between(th, -100 * sig_xip / xip0, 100 * sig_xip / xip0, color="#cbd5e1", alpha=0.55, label=r"UNIONS $1\sigma$ (3,626 deg$^2$)")
    for key in ("deflection", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(th, 100 * np.array(e["frac_xip"]), 100 * np.array(e["frac_xip_se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel(r"Separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \xi_+(\theta) / \xi_+(\theta)$ [%]")
    ax.set_title(r"Cosmic shear $\xi_+(\theta)$")
    ax.legend(fontsize=7.3, frameon=False, loc="lower left")

    ax = axes[1]
    m_xim = th >= 10.0  # above lmax=1024 band-limit rolloff of J_4
    ax.fill_between(th[m_xim], -100 * sig_xim[m_xim] / xim0[m_xim], 100 * sig_xim[m_xim] / xim0[m_xim], color="#cbd5e1", alpha=0.55, label=r"UNIONS $1\sigma$")
    for key in ("deflection", "defl_mag", "clustering", "all"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(th[m_xim], 100 * np.array(e["frac_xim"])[m_xim], 100 * np.array(e["frac_xim_se"])[m_xim], color=col, marker=mk, ms=4, lw=1.5, label=lbl)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(-4.0, 4.0)
    ax.set_xlabel(r"Separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \xi_-(\theta) / \xi_-(\theta)$ [%]")
    ax.set_title(r"Cosmic shear $\xi_-(\theta)$ ($\theta \geq 10'$)")

    ax = axes[2]
    fb = summary["fullsky_bmodes"]
    ell_fb = np.array(fb["ell_cen"])
    ax.axhline(fb["nl_e"], color="#475569", ls="--", lw=1.3, label=r"UNIONS shape noise $N_\ell$")
    ax.plot(ell_fb, fb["cl_e"], color="#94a3b8", ls=":", lw=1.5, label=r"Signal $C_\ell^{EE}$")
    b_styles = [
        ("reduced_shear", "#2b6cb0", "o", "Reduced shear"),
        ("magnification", "#059669", "D", "Magnification"),
        ("clustering", "#c53030", "v", "Source clustering"),
        ("all", "#1d2733", "P", "All combined"),
    ]
    for key, col, mk, lbl in b_styles:
        ax.plot(ell_fb, fb["cl_b"][key], color=col, marker=mk, ms=3.8, lw=1.5, label=f"$C_\\ell^{{BB}}$ ({lbl})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 2e-8)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell$ [sr]")
    ax.set_title("Induced B-modes (full-sky, zero mask leakage)")
    ax.legend(fontsize=6.8, frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_shear.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: GGL gamma_t (theta >= 10') and boost factor B(theta) - 1 (full 5'-150') ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    m_gt = th >= 10.0
    for li, lname in enumerate(summary["lens_specs"]):
        sig_gt = np.array(summary["unions_errors_3626"]["sigma_gt"][li])
        gt0 = np.array(summary["baseline"]["gt_all"][li])
        ax_top = axes[0, li]
        ax_top.fill_between(th[m_gt], -100 * sig_gt[m_gt] / gt0[m_gt], 100 * sig_gt[m_gt] / gt0[m_gt], color="#cbd5e1", alpha=0.55, label=r"UNIONS $1\sigma$")
        for key in ("deflection", "mag_flux", "defl_mag", "clustering", "all"):
            col, mk, lbl = palette[key]
            g = summary["effects"][key]["gt_all"][li]
            ax_top.errorbar(th[m_gt], 100 * np.array(g["frac"])[m_gt], 100 * np.array(g["frac_se"])[m_gt], color=col, marker=mk, ms=4, lw=1.5, label=lbl)
        ax_top.axhline(0, color="k", lw=0.6)
        ax_top.set_xscale("log")
        ax_top.set_ylim(-3.0, 3.0)
        ax_top.set_title(f"GGL $\\gamma_t(\\theta)$ ($\\theta \\geq 10'$): {lname}")
        if li == 0:
            ax_top.set_ylabel(r"$\Delta \gamma_t(\theta) / \gamma_t(\theta)$ [%]")
            ax_top.legend(fontsize=7.3, frameon=False, loc="lower left")

        ax_bot = axes[1, li]
        for key in ("deflection", "mag_flux_size", "defl_mag", "clustering", "all"):
            col, mk, lbl = palette[key]
            b = summary["effects"][key]["boost"][li]
            ax_bot.errorbar(th, 100 * np.array(b["mean"]), 100 * np.array(b["se"]), color=col, marker=mk, ms=4, lw=1.5, label=lbl)
        ax_bot.axhline(0, color="k", lw=0.6)
        ax_bot.set_xscale("log")
        ax_bot.set_xlabel(r"Separation $\theta$ [arcmin]")
        ax_bot.set_title(f"Boost factor $B(\\theta) - 1$: {lname}")
        if li == 0:
            ax_bot.set_ylabel(r"Boost factor $B(\theta) - 1$ [%]")
            ax_bot.legend(fontsize=7.3, frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_ggl.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Magnification response (flux vs flux+size sign flip) and clean n(z) shift ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    scan = summary["magnification_response"]["rad_scan"]
    rc = [r["rad_min_arcsec"] for r in scan]
    ax = axes[0]
    ax.plot(rc, [r["c_mag_flux_only"] for r in scan], "o-", color="#d97706", lw=1.8, label="Flux magnification only")
    ax.plot(rc, [r["c_mag_flux_size"] for r in scan], "s-", color="#059669", lw=1.8, label="Flux + size magnification")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.axvline(0.42, color="#64748b", lw=0.9, ls=":", label=r"Fiducial $r_{\min} = 0.42''$")
    ax.set_xlabel(r"Minimum measured radius $r_{\min}$ [arcsec]")
    ax.set_ylabel(r"Net magnification bias $c_{\rm mag} = 2(\alpha - 1)$")
    ax.set_title(r"Size cut flips UNIONS source $c_{\rm mag}$")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[1]
    zb = summary["magnification_response"]["z_bins"]
    zc = [0.5 * (b["z_lo"] + b["z_hi"]) for b in zb]
    ax.plot(zc, [b["c_mag_flux_only"] for b in zb], "o-", color="#d97706", lw=1.8, label="Flux only")
    ax.plot(zc, [b["c_mag_flux_size"] for b in zb], "s-", color="#059669", lw=1.8, label="Flux + size")
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("Source redshift $z$")
    ax.set_ylabel(r"$c_{\rm mag}(z)$")
    ax.set_title(r"$c_{\rm mag}$ vs redshift ($r_{\min}=0.42''$)")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    ax = axes[2]
    nz0 = np.array(summary["baseline"]["nz"])
    ax_twin = ax.twinx()
    ax_twin.fill_between(nz_z, 0, nz0, color="#cbd5e1", alpha=0.35)
    ax_twin.set_ylabel(r"Baseline $n(z)$", color="#64748b")
    ax_twin.tick_params(axis="y", labelcolor="#64748b")
    for key in ("mag_flux", "mag_flux_size", "defl_mag"):
        col, mk, lbl = palette[key]
        e = summary["effects"][key]
        ax.errorbar(nz_z, 1e3 * np.array(e["dnz"]), 1e3 * np.array(e["dnz_se"]), color=col, lw=1.5, label=f"{lbl} ($\\Delta\\bar z={e['delta_mean_z']:+.4f}$)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("True redshift $z$")
    ax.set_ylabel(r"$10^3\,\Delta n(z)$")
    ax.set_title(r"Magnification shift in source $n(z)$")
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sources_from_cosmology_nz_mag.png", dpi=180)
    plt.close(fig)
    print(f"Regenerated 3 polished figures in {FIG_DIR}", flush=True)


def main() -> None:
    with open(RESULTS_PATH) as f:
        summary = json.load(f)
    summary["fullsky_bmodes"] = compute_fullsky_bmodes(summary)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    make_figures(summary)


if __name__ == "__main__":
    main()
