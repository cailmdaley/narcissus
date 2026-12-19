"""Validate SuperEasy massive neutrino linear response in `narcissus.fields.nbody`.

Note: `validation/validate_neutrinos.py` validates CAMB `delta_tot` vs `delta_cdm` shell spectra
and Born lensing weights for the lognormal path. This script validates the dynamical
SuperEasy factor on the particle-mesh Poisson kernel (Chen, Upadhye & Wong 2021,
arXiv:2011.12504; Pierobon et al. 2024, arXiv:2410.05816).

Produces `validation/results/nbody_neutrinos_validation.json` and `docs/figures/nbody_neutrinos.png`:
  1. `supereasy_factor` `S(k, a) = delta_m / delta_cb` vs CAMB `sqrt(P_tot / P_cb)` for
     sum m_nu in {0.06, 0.15, 0.315} eV (3 degenerate species) at z = 0, 1, 3.
  2. Paired-IC 3D PM box power suppression `P_m(k; m_nu) / P_m(k; 0)` at z = 0 (64^3 particles,
     2x mesh, 16 steps from a_init = 0.05 to 1.0, L = 1000 and 400 Mpc/h) against CAMB linear
     and CAMB HMcode-2020 (`mead2020`) nonlinear ratios, and against `neutrinos=False`.
  3. Reverse-mode gradient of `pm_particles` and `pm_shells` wrt `cosmo.m_nu` vs central FD.
  4. Wall-time overhead of `neutrinos=True` vs `neutrinos=False` on 64^3, 2x mesh, 10 steps.

Run with:
    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \\
        .venv/bin/python validation/validate_nbody_neutrinos.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import camb
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import nbody

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

H = 0.6766
OMEGA_M = 0.30966
OMEGA_B = 0.04897
A_S = 2.105e-9
N_S = 0.9665


def _camb_pk(mnu: float, redshifts: list[float], *, nonlinear: bool = False):
    omch2 = (OMEGA_M - OMEGA_B) * H**2 - (mnu / 93.14 if mnu > 0 else 0.0)
    kw = dict(mnu=0.0, num_massive_neutrinos=0) if mnu == 0 else dict(
        mnu=mnu, num_massive_neutrinos=3, neutrino_hierarchy="degenerate"
    )
    pars = camb.set_params(
        H0=100.0 * H,
        ombh2=OMEGA_B * H**2,
        omch2=omch2,
        As=A_S,
        ns=N_S,
        halofit_version="mead2020",
        **kw,
    )
    pars.set_matter_power(redshifts=redshifts, kmax=5.0, nonlinear=nonlinear)
    res = camb.get_results(pars)
    kh, z, pk_tot = res.get_matter_power_spectrum(
        minkh=1e-4, maxkh=3.0, npoints=300, var1="delta_tot", var2="delta_tot"
    )
    _, _, pk_cb = res.get_matter_power_spectrum(
        minkh=1e-4, maxkh=3.0, npoints=300, var1="delta_nonu", var2="delta_nonu"
    )
    return kh, z, pk_tot, pk_cb


def _power_spectrum_3d(delta: np.ndarray, box_mpc: float, k_edges_mpc: np.ndarray):
    n = delta.shape[0]
    dk = np.fft.rfftn(delta)
    pk3 = (np.abs(dk) ** 2) * (box_mpc**3 / n**6)
    kf = 2.0 * np.pi / box_mpc
    kx = np.fft.fftfreq(n, 1.0 / n) * kf
    kz = np.fft.rfftfreq(n, 1.0 / n) * kf
    kk = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = np.ones_like(pk3)
    w[:, :, 1 : (n + 1) // 2] = 2.0
    kc, pc, nc = [], [], []
    for lo, hi in zip(k_edges_mpc[:-1], k_edges_mpc[1:]):
        m = (kk >= lo) & (kk < hi) & (kk > 0)
        cnt = np.sum(w[m])
        if cnt >= 12:
            kc.append(float(np.sum(w[m] * kk[m]) / cnt))
            pc.append(float(np.sum(w[m] * pk3[m]) / cnt))
            nc.append(int(cnt))
    return np.asarray(kc), np.asarray(pc), np.asarray(nc)


def _run_pm_total_pk(
    mnu: float,
    latents: jax.Array,
    box_mpc: float,
    k_mpc_ic: np.ndarray,
    pk_cb_init_scaled: np.ndarray,
    k_edges_mpc: np.ndarray,
    *,
    a_init: float = 0.05,
    n_steps: int = 16,
    mesh_factor: int = 2,
    neutrinos: bool = True,
):
    cosmo = theory.Cosmology(
        omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, A_s=A_S, m_nu=mnu
    )
    delta_ic = nbody.linear_field(
        latents, box_mpc, jnp.asarray(k_mpc_ic), jnp.asarray(pk_cb_init_scaled)
    )
    x, _ = nbody.pm_particles(
        cosmo,
        delta_ic,
        box_size=box_mpc,
        a_final=1.0,
        a_init=a_init,
        n_steps=n_steps,
        mesh_factor=mesh_factor,
        neutrinos=neutrinos,
        num_massive_neutrinos=3,
    )
    n = latents.shape[0]
    counts = nbody._cic_paint(x, jnp.ones(n**3, dtype=x.dtype), n, box_mpc / n)
    delta_cb = counts.reshape((n, n, n)) - 1.0
    if mnu > 0 and neutrinos:
        delta_m = nbody.cb_to_total_matter_mesh(
            delta_cb, box_mpc, 1.0, cosmo, num_massive_neutrinos=3
        )
    else:
        delta_m = delta_cb
    kc, pm, nc = _power_spectrum_3d(np.asarray(delta_m, dtype=np.float64), box_mpc, k_edges_mpc)
    _, pcb, _ = _power_spectrum_3d(np.asarray(delta_cb, dtype=np.float64), box_mpc, k_edges_mpc)
    return kc, pm, pcb, nc


def check_linear_response():
    mnus = [0.06, 0.15, 0.315]
    zs = [0.0, 1.0, 3.0]
    out = {}
    curves = {}
    for mnu in mnus:
        kh, z, pk_tot, pk_cb = _camb_pk(mnu, zs, nonlinear=False)
        k_mpc = kh * H
        cosmo = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, A_s=A_S, m_nu=mnu)
        res_m = {}
        for iz, zv in enumerate(z):
            s_camb = np.sqrt(pk_tot[iz] / pk_cb[iz])
            s_se = np.asarray(
                nbody.supereasy_factor(jnp.asarray(k_mpc), 1.0 / (1.0 + zv), cosmo, num_massive_neutrinos=3)
            )
            max_abs = float(np.max(np.abs(s_se - s_camb)))
            res_m[f"z{int(round(zv))}_max_abs_err"] = max_abs
            if zv == 0.0:
                curves[mnu] = (kh, s_camb, s_se)
        out[f"mnu_{mnu:.3f}"] = res_m
        print(f"[transfer] m_nu={mnu:.3f} eV: {res_m}")
    return out, curves


def check_pm_boxes():
    n = 64
    a_init = 0.05
    z_init = 1.0 / a_init - 1.0
    n_steps = 16
    mesh_factor = 2
    mnus = [0.0, 0.15, 0.315]

    cosmo0 = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, A_s=A_S, m_nu=0.0)
    bg0 = nbody.background(cosmo0)
    d1_init = float(bg0.at(bg0.d1, jnp.array(a_init)))

    # Fetch CAMB linear (at z=0 and z_init) and nonlinear mead2020 (at z=0)
    camb_lin = {}
    camb_nl = {}
    for mnu in mnus:
        kh, z, pt, pcb = _camb_pk(mnu, [0.0, z_init], nonlinear=False)
        camb_lin[mnu] = (kh, z, pt, pcb)
        kh_nl, _, pt_nl, _ = _camb_pk(mnu, [0.0], nonlinear=True)
        camb_nl[mnu] = (kh_nl, pt_nl[0])

    # Convert P(k) from (Mpc/h)^3 to Mpc^3 and k from h/Mpc to Mpc^-1
    kh_ref, z_ref, pt0_lin, _ = camb_lin[0.0]
    z_ref = np.asarray(z_ref)
    iz0 = int(np.argmin(np.abs(z_ref - 0.0)))
    iz_i = int(np.argmin(np.abs(z_ref - z_init)))
    k_mpc_ic = kh_ref * H

    latents = jax.random.normal(jax.random.key(17), (n, n, n), dtype=jnp.float32)

    box_configs = [
        ("L1000", 1000.0 / H, np.geomspace(0.012, 0.18, 12) * H),
        ("L400", 400.0 / H, np.geomspace(0.04, 0.45, 12) * H),
    ]

    summary = {"n": n, "mesh_factor": mesh_factor, "n_steps": n_steps, "a_init": a_init}
    plot_data = {"kh_ref": kh_ref, "camb_lin": {}, "camb_nl": {}, "boxes": {}}

    for mnu in (0.15, 0.315):
        plot_data["camb_lin"][mnu] = camb_lin[mnu][2][iz0] / pt0_lin[iz0]
        plot_data["camb_nl"][mnu] = camb_nl[mnu][1] / camb_nl[0.0][1]

    for label, box_mpc, k_edges in box_configs:
        t0 = time.perf_counter()
        pk0_ic = (camb_lin[0.0][3][iz_i] / H**3) / (d1_init**2)
        kc, pm0, _, _ = _run_pm_total_pk(
            0.0, latents, box_mpc, k_mpc_ic, pk0_ic, k_edges,
            a_init=a_init, n_steps=n_steps, mesh_factor=mesh_factor, neutrinos=False,
        )
        kh_bin = kc / H
        box_res = {}
        box_plot = {"kh": kh_bin, "on": {}, "off": {}}
        for mnu in (0.15, 0.315):
            pk_ic = (camb_lin[mnu][3][iz_i] / H**3) / (d1_init**2)
            _, pm_on, _, _ = _run_pm_total_pk(
                mnu, latents, box_mpc, k_mpc_ic, pk_ic, k_edges,
                a_init=a_init, n_steps=n_steps, mesh_factor=mesh_factor, neutrinos=True,
            )
            _, pm_off, _, _ = _run_pm_total_pk(
                mnu, latents, box_mpc, k_mpc_ic, pk_ic, k_edges,
                a_init=a_init, n_steps=n_steps, mesh_factor=mesh_factor, neutrinos=False,
            )
            r_on = pm_on / pm0
            r_off = pm_off / pm0
            r_lin_i = np.interp(kh_bin, kh_ref, plot_data["camb_lin"][mnu])
            r_nl_i = np.interp(kh_bin, kh_ref, plot_data["camb_nl"][mnu])

            lo_mask = kh_bin <= 0.1
            hi_mask = kh_bin > 0.1
            err_lin_lo = float(np.max(np.abs(r_on[lo_mask] - r_lin_i[lo_mask]))) if np.any(lo_mask) else None
            err_nl_all = float(np.max(np.abs(r_on - r_nl_i)))
            err_off_all = float(np.max(np.abs(r_off - r_nl_i)))
            box_res[f"mnu_{mnu:.3f}"] = {
                "max_abs_vs_camb_lin_k_le_0p1": err_lin_lo,
                "max_abs_vs_camb_nl": err_nl_all,
                "max_abs_no_nu_vs_camb_nl": err_off_all,
                "r_on_min": float(np.min(r_on)),
                "r_nl_min": float(np.min(r_nl_i)),
            }
            box_plot["on"][mnu] = r_on
            box_plot["off"][mnu] = r_off
            print(
                f"[box {label}] m_nu={mnu:.3f}: max|R_on - R_lin(k<=0.1)|={err_lin_lo}, "
                f"max|R_on - R_nl|={err_nl_all:.4f} (no-nu={err_off_all:.4f})"
            )
        print(f"[box {label}] done in {time.perf_counter() - t0:.1f}s")
        summary[label] = box_res
        plot_data["boxes"][label] = box_plot

    return summary, plot_data


def check_gradients_and_speed():
    # Gradient wrt m_nu through pm_particles and pm_shells
    n, box = 8, 200.0
    k1, k2, k3 = jax.random.split(jax.random.key(5), 3)
    delta = 0.08 * jax.random.normal(k1, (n, n, n), dtype=jnp.float64)
    wx = jax.random.normal(k2, (n**3, 3), dtype=jnp.float64)

    def loss_p(m_nu):
        cosmo = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, m_nu=m_nu)
        x, _ = nbody.pm_particles(
            cosmo, delta, box_size=box, a_init=0.2, n_steps=3, mesh_factor=1, num_massive_neutrinos=3
        )
        return jnp.sum(x * wx)

    m0, eps = 0.15, 1e-5
    ad_p = float(jax.grad(loss_p)(m0))
    fd_p = (float(loss_p(m0 + eps)) - float(loss_p(m0 - eps))) / (2.0 * eps)
    rel_p = abs(ad_p - fd_p) / max(abs(fd_p), 1e-12)

    nside = 4
    chi_edges = np.array([50.0, 150.0, 250.0])
    ws = jax.random.normal(k3, (2, 12 * nside**2), dtype=jnp.float64)

    def loss_s(m_nu):
        cosmo = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, m_nu=m_nu)
        sh = nbody.pm_shells(
            cosmo, delta, box_size=box, chi_edges=chi_edges, nside=nside,
            a_init=0.3, n_steps_init=1, mesh_factor=1, n_blocks=2, num_massive_neutrinos=3,
        )
        return jnp.sum(sh * ws)

    ad_s = float(jax.grad(loss_s)(m0))
    fd_s = (float(loss_s(m0 + eps)) - float(loss_s(m0 - eps))) / (2.0 * eps)
    rel_s = abs(ad_s - fd_s) / max(abs(fd_s), 1e-12)
    print(f"[grad] pm_particles d/dm_nu rel_err={rel_p:.3e}, pm_shells d/dm_nu rel_err={rel_s:.3e}")

    # Speed overhead at 64^3, mesh_factor=2, 10 steps
    nb, box_b = 64, 500.0 / H
    d_b = 0.05 * jax.random.normal(jax.random.key(9), (nb, nb, nb), dtype=jnp.float32)
    cosmo_b = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, m_nu=0.15)
    run_off = jax.jit(lambda d: nbody.pm_particles(cosmo_b, d, box_size=box_b, n_steps=10, mesh_factor=2, neutrinos=False)[0])
    run_on = jax.jit(lambda d: nbody.pm_particles(cosmo_b, d, box_size=box_b, n_steps=10, mesh_factor=2, neutrinos=True, num_massive_neutrinos=3)[0])
    run_off(d_b).block_until_ready()
    run_on(d_b).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(3):
        run_off(d_b).block_until_ready()
    t_off = (time.perf_counter() - t0) / 3.0
    t0 = time.perf_counter()
    for _ in range(3):
        run_on(d_b).block_until_ready()
    t_on = (time.perf_counter() - t0) / 3.0
    print(f"[speed] 64^3 2x mesh 10 steps: off={t_off:.3f}s, on={t_on:.3f}s, ratio={t_on/t_off:.3f}")
    return {
        "grad_pm_particles_mnu_rel_err": rel_p,
        "grad_pm_shells_mnu_rel_err": rel_s,
        "speed_64_m2_s10_off_s": round(t_off, 4),
        "speed_64_m2_s10_on_s": round(t_on, 4),
        "speed_ratio": round(t_on / t_off, 3),
    }


def make_figure(tr_curves: dict, plot_data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: S(k, z=0) vs CAMB
    ax = axes[0]
    for mnu, col in [(0.06, "C0"), (0.15, "C1"), (0.315, "C2")]:
        kh, s_camb, s_se = tr_curves[mnu]
        ax.plot(kh, s_camb, "-", color=col, lw=1.6, label=rf"CAMB $\sum m_\nu={mnu}$ eV")
        ax.plot(kh, s_se, "--", color="k", lw=0.9, alpha=0.8)
    ax.plot([], [], "--", color="k", lw=0.9, label="SuperEasy")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 2.0)
    ax.set_xlabel(r"$k\,[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$\delta_m(k) / \delta_{cb}(k)$ at $z=0$")
    ax.set_title("Linear-response transfer ratio")
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel 2: P_m(k; m_nu) / P_m(k; 0)
    ax = axes[1]
    kh_ref = plot_data["kh_ref"]
    for mnu, col in [(0.15, "C1"), (0.315, "C2")]:
        ax.plot(kh_ref, plot_data["camb_nl"][mnu], "-", color=col, lw=1.5, label=rf"CAMB HMcode-2020 ({mnu} eV)")
        ax.plot(kh_ref, plot_data["camb_lin"][mnu], ":", color=col, lw=1.1, label=rf"CAMB linear ({mnu} eV)")
        for lbl, mk in [("L1000", "o"), ("L400", "^")]:
            kh_b = plot_data["boxes"][lbl]["kh"]
            ax.plot(kh_b, plot_data["boxes"][lbl]["on"][mnu], mk, color=col, ms=4)
            ax.plot(kh_b, plot_data["boxes"][lbl]["off"][mnu], mk, color=col, ms=3.5, mfc="none", alpha=0.55)
    ax.plot([], [], "ko", ms=4, label="PM SuperEasy ($L=1000$)")
    ax.plot([], [], "k^", ms=4, label="PM SuperEasy ($L=400$)")
    ax.plot([], [], "ko", ms=3.5, mfc="none", alpha=0.6, label="PM no neutrinos (open)")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 0.5)
    ax.set_ylim(0.74, 1.01)
    ax.set_xlabel(r"$k\,[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$P_m(k; \sum m_\nu) / P_m(k; 0)$")
    ax.set_title(r"Total-matter suppression ($z=0$)")
    ax.legend(fontsize=6.8, loc="lower left")

    # Panel 3: residual vs CAMB HMcode-2020 (and Pierobon+24 0.25% band)
    ax = axes[2]
    ax.axhspan(-0.25, 0.25, color="0.88", label=r"$\pm 0.25\%$ (Pierobon+24)")
    ax.axhline(0.0, color="k", ls="--", lw=0.8)
    for mnu, col in [(0.15, "C1"), (0.315, "C2")]:
        for lbl, mk in [("L1000", "o"), ("L400", "^")]:
            kh_b = plot_data["boxes"][lbl]["kh"]
            r_nl_i = np.interp(kh_b, kh_ref, plot_data["camb_nl"][mnu])
            diff_pct = 100.0 * (plot_data["boxes"][lbl]["on"][mnu] - r_nl_i) / r_nl_i
            ax.plot(
                kh_b, diff_pct, mk, color=col, ms=4,
                label=rf"{mnu} eV ({lbl})" if True else None,
            )
    ax.set_xscale("log")
    ax.set_xlim(0.01, 0.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel(r"$k\,[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$(R_{\mathrm{PM}} - R_{\mathrm{HMcode}}) / R_{\mathrm{HMcode}}$ [%]")
    ax.set_title("Residual vs CAMB HMcode-2020")
    ax.legend(fontsize=7.0, loc="lower left")

    for ax in axes:
        ax.xaxis.set_minor_formatter(plt.NullFormatter())

    fig.tight_layout()
    out_path = PLOTS_DIR / "nbody_neutrinos.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def main():
    tr_summary, tr_curves = check_linear_response()
    box_summary, plot_data = check_pm_boxes()
    gs = check_gradients_and_speed()
    out = {
        "linear_response": tr_summary,
        "pm_boxes": box_summary,
        "gradients_and_speed": gs,
    }
    make_figure(tr_curves, plot_data)
    res_path = RESULTS_DIR / "nbody_neutrinos_validation.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[done] saved {res_path}")


if __name__ == "__main__":
    main()
