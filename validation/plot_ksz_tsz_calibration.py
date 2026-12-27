"""Validate calibrated tSZ (`S19_TSZ_PARAMS`, `model="battaglia"`) and mass-filtered kSZ (`linear_velocity_rms(..., M=M)`).

Evaluates one-halo tSZ (`C_ell^{yy}`) and kSZ (`D_ell`) spectra directly from
`narcissus.fields.baryonify` (using `halo_table(..., model="s19"|"s25"|"battaglia")` and
`linear_velocity_rms(cosmo, z, M=M)`) against Websky `tsz_2048.fits` and Websky `ksz.pdf`.
Reads the Websky catalog/velocity diagnostics from `validation/results/ksz_tsz_diagnosis.json`.

Writes `validation/results/ksz_tsz_calibration.json` and `docs/figures/ksz_tsz_calibration.png`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
DATA_DIR = Path("/scratch/cdaley/narcissus-work/emulators-data")
DIAG_JSON = ROOT / "validation" / "results" / "ksz_tsz_diagnosis.json"
OUT_JSON = ROOT / "validation" / "results" / "ksz_tsz_calibration.json"
FIG_OUT = ROOT / "docs" / "figures" / "ksz_tsz_calibration.png"

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)

_T08_DELTA = np.array([200, 300, 400, 600, 800, 1200, 1600, 2400, 3200], dtype=float)
_T08_A = np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 2.60e-1])
_T08_a = np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66])
_T08_b = np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41])
_T08_c = np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])


def tinker08_dndlog10M_200c(M, z):
    k = np.geomspace(1e-5, 1e2, 2048)
    pk = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.array([z]))[0])
    rho_m0 = COSMO.omega_m * theory.RHO_CRIT_H2 * COSMO.h**2
    kr = ((3.0 * M / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0))[:, None] * k[None]
    w = np.where(kr < 1e-3, 1.0 - 0.1 * kr**2, 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr, 1e-12) ** 3)
    sig2 = np.trapezoid(k**3 * pk * w**2, np.log(k), axis=-1) / (2.0 * math.pi**2)
    dlnsig_inv = -np.gradient(0.5 * np.log(sig2), np.log(M))
    ez = float(theory.hubble_e(COSMO, jnp.array(z)))
    delta_m = np.clip(200.0 / (COSMO.omega_m * (1.0 + z) ** 3 / ez**2), 200.0, 3200.0)
    ld, tab = math.log10(delta_m), np.log10(_T08_DELTA)
    alpha = 10.0 ** (-((0.75 / math.log10(delta_m / 75.0)) ** 1.2))
    A = np.interp(ld, tab, _T08_A) * (1.0 + z) ** -0.14
    a = np.interp(ld, tab, _T08_a) * (1.0 + z) ** -0.06
    b = np.interp(ld, tab, _T08_b) * (1.0 + z) ** (-alpha)
    c = np.interp(ld, tab, _T08_c)
    f = A * ((np.sqrt(sig2) / b) ** (-a) + 1.0) * np.exp(-c / sig2)
    return f * rho_m0 / M * dlnsig_inv * math.log(10.0)


def hankel(prof, r, ell, chi):
    return (2.0 * math.pi / chi**2) * np.trapezoid(
        prof[:, None, :] * j0(ell[None, :, None] * r[:, None, :] / chi) * r[:, None, :] ** 2,
        np.log(r)[:, None, :],
        axis=-1,
    )


def main() -> None:
    diag = json.loads(DIAG_JSON.read_text())
    ws_npz = np.load(DATA_DIR / "websky_cls.npz")
    ws_yy_full = ws_npz["tsz_websky"]

    ell_t = np.array([200, 300, 500, 700, 1000, 1500, 2000, 2500, 3000], dtype=float)
    ws_yy = np.array([float(np.mean(ws_yy_full[int(L) - 25 : int(L) + 26])) for L in ell_t])
    ws_ells_k = np.asarray(diag["ksz"]["ws_ells"], dtype=float)
    ws_dl_k = np.asarray(diag["ksz"]["ws_dl"], dtype=float)

    z_edges = np.geomspace(0.05, 4.55, 21)
    logM = np.linspace(12.0, 15.8, 77)
    dlogM = logM[1] - logM[0]
    M = 10.0**logM
    X = np.geomspace(1e-3, 10.0, 160)
    dlnX = math.log(X[1] / X[0])
    rg = np.geomspace(1e-3, 300.0, 512)
    cg = np.array([1.5, 2.5, 3.5, 4.5, 6.0])
    Mg = np.geomspace(5e11, 1e16, 28)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])

    # Build tables directly using narcissus.fields.baryonify.halo_table
    tabs = {}
    for key, mod, par in (
        ("s19", "s19", bfy.S19_PARAMS),
        ("s19_tsz", "s19", bfy.S19_TSZ_PARAMS),
        ("s25", "s25", bfy.S25_PARAMS),
        ("battaglia", "battaglia", bfy.BATTAGLIA_PARAMS),
    ):
        tabs[key] = bfy.halo_table(
            par, COSMO, jnp.asarray(z_mids), jnp.asarray(Mg), jnp.asarray(cg),
            proj_cutoff=50.0, model=mod, r=rg, n_grid=2048,
        )
        print(f"Built HaloTable({key})", flush=True)

    cl_tsz = {k: np.zeros(ell_t.size) for k in ("s19", "s19_tsz", "s25", "battaglia")}
    cl_ksz = {k: np.zeros(ws_ells_k.size) for k in ("b16_unfilt", "b16_filt", "b16_filt_pix4096", "s25_filt")}
    pref_k = (1e6 * theory.T_CMB / theory.C_KMS) ** 2

    for iz, (z0, z1) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        zm = float(z_mids[iz])
        chi0, chi1, chim = np.asarray(theory.comoving_distance(COSMO, jnp.array([z0, z1, zm])))
        w = (4.0 * math.pi / 3.0) * (chi1**3 - chi0**3) * tinker08_dndlog10M_200c(M, zm) * dlogM / (4.0 * math.pi)
        R200 = np.asarray(bfy.r200c(COSMO, jnp.asarray(M), jnp.array(zm)))
        c_arr = np.asarray(bfy.duffy08_concentration(jnp.asarray(M), jnp.full(M.size, zm), COSMO.h))
        r_mat = X[None, :] * R200[:, None]  # (nM, nX)
        ln_r_tab = np.log(rg)
        ln_r_mat = np.log(r_mat)

        # tSZ one-halo (truncated at 5 R_200c as Websky)
        for key in ("s19", "s19_tsz", "s25", "battaglia"):
            tab = tabs[key]
            y_curves = np.asarray(bfy._halo_curves(tab, tab.y, jnp.full(M.size, zm), jnp.asarray(M), jnp.asarray(c_arr)))
            y_interp = np.array([np.interp(ln_r_mat[i], ln_r_tab, y_curves[i]) for i in range(M.size)])
            y_interp *= (X[None, :] <= 5.0)
            u_y = hankel(y_interp, r_mat, ell_t, chim)  # (nM, n_ell)
            cl_tsz[key] += np.sum(w[:, None] * u_y**2 * (M[:, None] > 1e12), axis=0)

        # kSZ one-halo (M_200c >= 1e13, theta_200c > 0.5', compensated at R_3 as Websky)
        sel_k = (M >= 1e13) & ((R200 / chim) * (180.0 / math.pi) * 60.0 > 0.5)
        if np.any(sel_k):
            Ms = M[sel_k]
            cs = c_arr[sel_k]
            ws = w[sel_k]
            Rs = R200[sel_k]
            rm = r_mat[sel_k]
            ln_rm = ln_r_mat[sel_k]
            om_z = COSMO.omega_m * (1.0 + zm) ** 3 / float(theory.hubble_e(COSMO, jnp.array(zm))) ** 2
            x3 = ws_ells_k[None, :] * ((200.0 / (3.0 * om_z)) ** (1.0 / 3.0) * Rs[:, None] / chim)
            w3 = 3.0 * (np.sin(x3) - x3 * np.cos(x3)) / x3**3

            sig_u = float(bfy.linear_velocity_rms(COSMO, zm))
            sig_f = np.asarray(bfy.linear_velocity_rms(COSMO, zm, M=jnp.asarray(Ms)))

            for key, mod_key in (("b16", "battaglia"), ("s25", "s25")):
                tab = tabs[mod_key]
                tau_c = np.asarray(bfy._halo_curves(tab, tab.tau, jnp.full(Ms.size, zm), jnp.asarray(Ms), jnp.asarray(cs)))
                tau_m = np.array([np.interp(ln_rm[i], ln_r_tab, tau_c[i]) for i in range(Ms.size)])
                u_t = hankel(tau_m, rm, ws_ells_k, chim)
                tau_tot = (2.0 * math.pi / chim**2) * np.sum(tau_m * rm**2, axis=-1) * dlnX
                u_comp = u_t - tau_tot[:, None] * w3
                if key == "b16":
                    cl_ksz["b16_unfilt"] += pref_k * sig_u**2 * np.sum(ws[:, None] * u_comp**2, axis=0)
                    cl_ksz["b16_filt"] += pref_k * np.sum((sig_f**2 * ws)[:, None] * u_comp**2, axis=0)
                else:
                    cl_ksz["s25_filt"] += pref_k * np.sum((sig_f**2 * ws)[:, None] * u_comp**2, axis=0)

    # Analytic HEALPix nside=4096 pixel window
    omega_pix = 4.0 * math.pi / (12.0 * 4096.0**2)
    pix4096_sq = np.exp(-ws_ells_k * (ws_ells_k + 1.0) * omega_pix / 12.0)
    cl_ksz["b16_filt_pix4096"] = cl_ksz["b16_filt"] * pix4096_sq

    dl_k = {k: (ws_ells_k * (ws_ells_k + 1.0) / (2.0 * math.pi) * v) for k, v in cl_ksz.items()}

    # Print summary ratios
    print("\n=== tSZ C_ell^{yy} / Battaglia 2012 (model='battaglia') ===")
    for k in ("s19", "s25", "s19_tsz"):
        r_b12 = cl_tsz[k] / cl_tsz["battaglia"]
        r_ws = cl_tsz[k] / ws_yy
        print(f"  {k:10s} / B12  @ [300,500,1000,1500,2000,3000]: {[round(float(x), 4) for x in r_b12[[1,2,4,5,6,8]]]}")
        print(f"  {k:10s} / Websky @ [300,500,1000,1500,2000,3000]: {[round(float(x), 4) for x in r_ws[[1,2,4,5,6,8]]]}")
    print(f"  {'battaglia':10s} / Websky @ [300,500,1000,1500,2000,3000]: {[round(float(x), 4) for x in (cl_tsz['battaglia']/ws_yy)[[1,2,4,5,6,8]]]}")

    print("\n=== kSZ D_ell / Websky Halo (ksz.pdf) ===")
    for k, v in dl_k.items():
        rat = v / ws_dl_k
        print(f"  {k:18s}: ratios={[round(float(x), 4) for x in rat]} mean={float(np.mean(rat)):.4f}")

    out = {
        "ell_tsz": ell_t.tolist(),
        "websky_yy": ws_yy.tolist(),
        "cl_tsz": {k: v.tolist() for k, v in cl_tsz.items()},
        "tsz_ratio_to_battaglia": {k: (cl_tsz[k] / cl_tsz["battaglia"]).tolist() for k in ("s19", "s25", "s19_tsz")},
        "tsz_ratio_to_websky": {k: (cl_tsz[k] / ws_yy).tolist() for k in ("s19", "s25", "s19_tsz", "battaglia")},
        "ell_ksz": ws_ells_k.tolist(),
        "websky_ksz_dl_uK2": ws_dl_k.tolist(),
        "ksz_dl_uK2": {k: v.tolist() for k, v in dl_k.items()},
        "ksz_ratio_to_websky": {k: (v / ws_dl_k).tolist() for k, v in dl_k.items()},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)

    # Plot 3-panel summary figure
    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # Panel 1: tSZ C_ell^{yy} normalized to Battaglia 2012 (and showing Websky map)
    ax = axes[0]
    pref_t = ell_t * (ell_t + 1.0) / (2.0 * math.pi) * 1e12  # D_ell^{yy} * 1e12
    ax.loglog(ell_t, pref_t * ws_yy, "k-", lw=1.8, label="Websky map (tsz_2048)")
    ax.loglog(ell_t, pref_t * cl_tsz["battaglia"], "C0o--", lw=1.4, ms=4.5, label='baryonify("battaglia") 1h')
    ax.loglog(ell_t, pref_t * cl_tsz["s19_tsz"], "C2s-", lw=1.4, ms=4.0, label="baryonify(S19_TSZ_PARAMS) 1h")
    ax.loglog(ell_t, pref_t * cl_tsz["s25"], "C1^-", lw=1.2, ms=4.0, label="baryonify(S25_PARAMS) 1h")
    ax.loglog(ell_t, pref_t * cl_tsz["s19"], "C3:", lw=1.5, label="baryonify(S19_PARAMS) 1h")
    ax.set_xticks([200, 500, 1000, 2000, 3000])
    ax.set_xticklabels(["200", "500", "1000", "2000", "3000"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlabel=r"Multipole $\ell$", ylabel=r"$10^{12}\,\ell(\ell+1) C_\ell^{yy} / 2\pi$", title="tSZ power spectrum calibration")
    ax.legend(fontsize=7.3, loc="lower right")

    # Panel 2: kSZ velocity RMS filter & Websky halo velocities
    ax = axes[1]
    vt = [row for row in diag["ksz"]["vel_table"] if row["var_ratio_mw_over_nar"] is not None]
    z_bin = np.array([0.5 * (r["z_lo"] + r["z_hi"]) for r in vt])
    ax.axhline(1.0, color="k", ls="--", lw=0.8, label="Unfiltered linear theory")
    ax.plot(z_bin, [r["var_ratio_ws_over_nar"] for r in vt], "o-", color="0.5", ms=4.5, lw=1.3, label="Websky halos (all, unweighted)")
    ax.plot(z_bin, [r["var_ratio_mw_over_nar"] for r in vt], "s-", color="C3", ms=5.0, lw=1.5, label=r"Websky halos ($M^2$-weighted)")
    # Overlay top-hat filter ratio at M = 1e14 and 3e14 Msun
    r_14 = float(bfy.linear_velocity_rms(COSMO, 0.5, M=1e14) / bfy.linear_velocity_rms(COSMO, 0.5)) ** 2
    r_3e14 = float(bfy.linear_velocity_rms(COSMO, 0.5, M=3e14) / bfy.linear_velocity_rms(COSMO, 0.5)) ** 2
    ax.axhline(r_14, color="C0", ls=":", lw=1.3, label=rf"Top-hat $W_{{\rm TH}}^2(R_L)$, $10^{{14}}\,M_\odot$ ({r_14:.2f})")
    ax.axhline(r_3e14, color="C2", ls="-.", lw=1.3, label=rf"Top-hat $W_{{\rm TH}}^2(R_L)$, $3\times 10^{{14}}\,M_\odot$ ({r_3e14:.2f})")
    ax.set(xlabel="Redshift $z$", ylabel=r"$\langle v_r^2 \rangle / \sigma_{v,\rm lin}^2(z)$", ylim=(0.72, 1.05), title="Halo velocity variance vs linear theory")
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 3: kSZ D_ell / Websky Halo (resolving the 1.24x offset)
    ax = axes[2]
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.axhspan(0.95, 1.05, color="0.88", alpha=0.6, label=r"$\pm 5\%$ band")
    ax.plot(ws_ells_k, dl_k["b16_unfilt"] / ws_dl_k, "C3o--", lw=1.4, ms=5, label=f"B16 + unfiltered v (mean {np.mean(dl_k['b16_unfilt']/ws_dl_k):.2f}x)")
    ax.plot(ws_ells_k, dl_k["b16_filt"] / ws_dl_k, "C0s-", lw=1.5, ms=5, label=f"B16 + filtered v(M) (mean {np.mean(dl_k['b16_filt']/ws_dl_k):.2f}x)")
    ax.plot(ws_ells_k, dl_k["b16_filt_pix4096"] / ws_dl_k, "C2^-", lw=1.4, ms=5, label=f"+ nside=4096 pixwin (mean {np.mean(dl_k['b16_filt_pix4096']/ws_dl_k):.2f}x)")
    ax.plot(ws_ells_k, dl_k["s25_filt"] / ws_dl_k, "C1d:", lw=1.3, ms=4.5, label=f"S25 + filtered v(M) (mean {np.mean(dl_k['s25_filt']/ws_dl_k):.2f}x)")
    ax.set(xlabel=r"Multipole $\ell$", ylabel=r"$D_\ell^{\rm kSZ} / D_\ell^{\rm Websky\ halo}$", ylim=(0.75, 1.40), title="kSZ offset resolved by $W_{\\rm TH}(k R_L)$")
    ax.legend(fontsize=7.0, loc="lower left")

    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {FIG_OUT}", flush=True)


if __name__ == "__main__":
    main()
