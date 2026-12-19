"""Validate `narcissus.fields.halos.find_halos` against Tinker et al. (2008) HMF and Tinker et al. (2010) bias.

Runs `512^3` boxes at two resolutions to span `10^12.5` to `10^15 Msun/h`:
- `1000 Mpc/h` (`emulator` and `pm`, `m_p ~ 6.5e11 Msun/h`) at `z = 0.0` and `z = 0.5`;
- `500 Mpc/h` (`pm`, `m_p ~ 8.1e10 Msun/h`) at `z = 0.0` and `z = 0.5`.

Measures `dn / d ln M_200m` against Tinker et al. (2008) and large-scale linear halo bias
`b(M) = P_hm(k) / P_mm(k)` (`k <= 0.08 h/Mpc`) against Tinker et al. (2010).
Writes `validation/results/halos_validation.json` and `docs/figures/halos_validation.png`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import halos, nbody

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"

# Quijote fiducial cosmology (matches jax_nbody_emulator training set)
H = 0.6711
COSMO = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=H, n_s=0.9624, sigma_8=0.834, A_s=None, m_nu=0.0)


def tinker08_10(cosmo: theory.Cosmology, log10_m_h: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Tinker et al. (2008) `dn / d ln M` in `(h/Mpc)^3` and Tinker et al. (2010) bias for `M_200m` in `Msun/h`."""
    h = float(cosmo.h)
    rho_m_mpc = float(cosmo.omega_m) * halos._RHO_CRIT_H2 * h * h
    rho_m_h = float(cosmo.omega_m) * halos._RHO_CRIT_H2  # (Msun/h) / (Mpc/h)^3
    k_mpc = np.geomspace(1e-4, 100.0, 4000)
    pk_mpc = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k_mpc), jnp.asarray(z)), dtype=np.float64)

    mass_msun = (10.0**log10_m_h) / h
    lnm = np.log(mass_msun)
    radius = (3.0 * mass_msun / (4.0 * math.pi * rho_m_mpc)) ** (1.0 / 3.0)
    x = k_mpc[None] * radius[:, None]
    w = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    sigma = np.sqrt(np.trapezoid(k_mpc**3 * pk_mpc * w**2 / (2.0 * math.pi**2), np.log(k_mpc), axis=1))
    dlninv = -np.gradient(np.log(sigma), lnm)

    # Tinker et al. (2008) Table 2, Delta = 200m
    alpha = 10.0 ** (-((0.75 / math.log10(200.0 / 75.0)) ** 1.2))
    a_ = 0.186 * (1.0 + z) ** -0.14
    a = 1.47 * (1.0 + z) ** -0.06
    b = 2.57 * (1.0 + z) ** -alpha
    c = 1.19
    f = a_ * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma**2)
    dn_dlnm_h = f * rho_m_h / (10.0**log10_m_h) * dlninv

    # Tinker et al. (2010) Table 2, Delta = 200m
    y = math.log10(200.0)
    nu = 1.686 / sigma
    big_a = 1.0 + 0.24 * y * math.exp(-((4.0 / y) ** 4))
    small_a = 0.44 * y - 0.88
    big_c = 0.019 + 0.107 * y + 0.19 * math.exp(-((4.0 / y) ** 4))
    bias = 1.0 - big_a * nu**small_a / (nu**small_a + 1.686**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4
    return dn_dlnm_h, bias


def _cic_delta_k(pos_mpc: np.ndarray, box_mpc: float, n_mesh: int) -> np.ndarray:
    """CIC overdensity Fourier modes on an `n_mesh^3` grid (deconvolving not needed for P_hm/P_mm ratio)."""
    pos_j = jnp.asarray(pos_mpc, dtype=jnp.float32)
    return np.asarray(nbody._density_k(pos_j, n_mesh, box_mpc))


def measure_hmf_and_bias(
    pos_part_mpc: np.ndarray,
    cat: halos.HaloCatalog,
    box_mpc: float,
    h: float,
    log10_edges_h: np.ndarray,
    *,
    n_mesh: int = 256,
    kmax_bias_h: float = 0.08,
) -> dict:
    """Compute HMF `dn/dlnM` and linear halo bias `b(M) = P_hm / P_mm` on large scales."""
    box_h = box_mpc * h
    vol_h = box_h**3
    log10_m200m_h = np.log10(np.maximum(cat.m200m * h, 1.0))
    log10_mfof_h = np.log10(np.maximum(cat.mass_fof * h, 1.0))

    dlnm = np.diff(log10_edges_h) * math.log(10.0)
    log10_cen_h = 0.5 * (log10_edges_h[:-1] + log10_edges_h[1:])

    cnt_200m, _ = np.histogram(log10_m200m_h, bins=log10_edges_h)
    cnt_fof, _ = np.histogram(log10_mfof_h, bins=log10_edges_h)
    dn_200m = cnt_200m / (vol_h * dlnm)
    dn_200m_err = np.sqrt(np.maximum(cnt_200m, 1)) / (vol_h * dlnm)
    dn_fof = cnt_fof / (vol_h * dlnm)

    # Large-scale halo-matter cross-spectrum / matter auto-spectrum for bias b(M)
    dm_k = _cic_delta_k(pos_part_mpc, box_mpc, n_mesh)
    kx, ky, kz = (np.asarray(a, dtype=np.float64) for a in nbody._wavevectors(n_mesh, box_mpc, np.float64))
    kk_h = np.sqrt(kx**2 + ky**2 + kz**2) / h
    mult = np.where(np.arange(kk_h.shape[-1]) == 0, 1.0, 2.0)[None, None, :] * np.ones_like(kk_h)
    mult[..., -1] = 1.0
    sel_k = (kk_h > 0.0) & (kk_h <= kmax_bias_h)
    pmm_modes = np.abs(dm_k[sel_k]) ** 2
    w_modes = mult[sel_k]
    n_modes = float(np.sum(w_modes))

    # Wider mass bins for bias (fewer noisy bins, at least 50 halos per bin)
    b_edges = np.linspace(log10_edges_h[0], log10_edges_h[-1], max(6, len(log10_edges_h) // 2))
    b_cen, b_val, b_err, b_cnt = [], [], [], []
    for lo, hi in zip(b_edges[:-1], b_edges[1:]):
        mask = (log10_m200m_h >= lo) & (log10_m200m_h < hi)
        nh = int(mask.sum())
        if nh < 50:
            continue
        dh_k = _cic_delta_k(cat.pos[mask], box_mpc, n_mesh)
        phm_modes = np.real(dh_k[sel_k] * np.conj(dm_k[sel_k]))
        # Mode-by-mode weighted estimator: b = sum(w * Re(dh dm*)) / sum(w * |dm|^2)
        b_hat = float(np.sum(w_modes * phm_modes) / np.sum(w_modes * pmm_modes))
        # Residual variance per mode: |dh - b dm|^2 -> Var(b_hat) = sum(w^2 |dh - b dm|^2 |dm|^2) / (sum w |dm|^2)^2
        resid2 = np.abs(dh_k[sel_k] - b_hat * dm_k[sel_k]) ** 2
        # For complex modes with multiplicity 2 (Hermitian pairs), divide effective dof by 2 for real/imag
        var_b = float(np.sum(w_modes * resid2 * pmm_modes) / (np.sum(w_modes * pmm_modes) ** 2))
        b_cen.append(float(np.mean(log10_m200m_h[mask])))
        b_val.append(b_hat)
        b_err.append(math.sqrt(max(var_b, 0.0)))
        b_cnt.append(nh)

    dn_t08, b_t10_hmf = tinker08_10(COSMO, log10_cen_h, cat.z)
    _, b_t10 = tinker08_10(COSMO, np.asarray(b_cen) if b_cen else np.array([13.0]), cat.z)

    return dict(
        z=cat.z,
        box_mpc_h=box_h,
        n_halos=cat.size,
        particle_mass_msun_h=cat.particle_mass * h,
        log10_m_h=log10_cen_h.tolist(),
        counts_200m=cnt_200m.tolist(),
        counts_fof=cnt_fof.tolist(),
        dn_dlnm_200m=dn_200m.tolist(),
        dn_dlnm_200m_err=dn_200m_err.tolist(),
        dn_dlnm_fof=dn_fof.tolist(),
        dn_dlnm_tinker08=dn_t08.tolist(),
        bias_log10_m_h=b_cen,
        bias_measured=b_val,
        bias_err=b_err,
        bias_counts=b_cnt,
        bias_tinker10=b_t10.tolist() if b_cen else [],
        bias_n_modes=n_modes,
        kmax_bias_h=kmax_bias_h,
    )


def plot_validation(data: dict, fig_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.5, 1.0]})

    styles = {
        "emu_1000_z0": dict(color="C2", marker="o", ms=4.5, label=r"Emulator $512^3$, $1000\,h^{-1}$Mpc ($z=0$)"),
        "pm_1000_z0": dict(color="C0", marker="s", ms=4.0, alpha=0.85, label=r"PM $512^3$, $1000\,h^{-1}$Mpc ($z=0$)"),
        "pm_500_z0": dict(color="C1", marker="^", ms=4.5, label=r"PM $512^3$, $500\,h^{-1}$Mpc ($z=0$)"),
        "emu_1000_z0.5": dict(color="C2", marker="o", ms=4.0, mfc="none", ls="--", label=r"Emulator $512^3$, $1000\,h^{-1}$Mpc ($z=0.5$)"),
        "pm_500_z0.5": dict(color="C1", marker="^", ms=4.0, mfc="none", ls="--", label=r"PM $512^3$, $500\,h^{-1}$Mpc ($z=0.5$)"),
    }

    # Smooth theory curves
    lgm_grid = np.linspace(12.2, 15.4, 200)
    dn0, b0 = tinker08_10(COSMO, lgm_grid, 0.0)
    dn5, b5 = tinker08_10(COSMO, lgm_grid, 0.5)

    # Left column: HMF
    ax_top, ax_rat = axes[0, 0], axes[1, 0]
    ax_top.loglog(10**lgm_grid, dn0, "k-", lw=1.3, label="Tinker et al. (2008) $z=0$")
    ax_top.loglog(10**lgm_grid, dn5, "k--", lw=1.1, alpha=0.7, label="Tinker et al. (2008) $z=0.5$")
    ax_rat.axhspan(0.9, 1.1, color="0.9", zorder=0)
    ax_rat.axhline(1.0, color="0.3", lw=0.8, ls="--")

    for key, st in styles.items():
        if key not in data["runs"]:
            continue
        r = data["runs"][key]
        m = 10 ** np.asarray(r["log10_m_h"])
        cnt = np.asarray(r["counts_200m"])
        dn = np.asarray(r["dn_dlnm_200m"])
        err = np.asarray(r["dn_dlnm_200m_err"])
        ref = np.asarray(r["dn_dlnm_tinker08"])
        # Only plot bins >= 25 particle mass and >= 10 halos
        mp = r["particle_mass_msun_h"]
        ok = (cnt >= 10) & (m >= 25.0 * mp)
        ax_top.errorbar(m[ok], dn[ok], yerr=err[ok], fmt=st["marker"], color=st["color"],
                        ms=st["ms"], mfc=st.get("mfc", st["color"]), alpha=st.get("alpha", 1.0),
                        label=st["label"], lw=0.8)
        ax_rat.errorbar(m[ok], dn[ok] / ref[ok], yerr=err[ok] / ref[ok],
                        fmt=st["marker"] + "-", color=st["color"], ms=st["ms"],
                        mfc=st.get("mfc", st["color"]), alpha=st.get("alpha", 1.0), lw=0.9)

    ax_top.set_ylabel(r"$dn / d\ln M_{200m}\;[(h/\mathrm{Mpc})^3]$")
    ax_top.set_ylim(1e-7, 2e-2)
    ax_top.legend(fontsize=7.2, loc="lower left")
    ax_top.set_title("Halo mass function ($M_{200m}$)")
    ax_rat.set_xscale("log")
    ax_rat.set_xlim(2e12, 2.5e15)
    ax_rat.set_ylim(0.5, 1.5)
    ax_rat.set_xlabel(r"$M_{200m}\;[h^{-1}M_\odot]$")
    ax_rat.set_ylabel(r"Ratio to Tinker (2008)")

    # Right column: Linear halo bias
    ax_top, ax_rat = axes[0, 1], axes[1, 1]
    ax_top.plot(10**lgm_grid, b0, "k-", lw=1.3, label="Tinker et al. (2010) $z=0$")
    ax_top.plot(10**lgm_grid, b5, "k--", lw=1.1, alpha=0.7, label="Tinker et al. (2010) $z=0.5$")
    ax_rat.axhspan(0.9, 1.1, color="0.9", zorder=0)
    ax_rat.axhline(1.0, color="0.3", lw=0.8, ls="--")

    for key, st in styles.items():
        if key not in data["runs"]:
            continue
        r = data["runs"][key]
        if not r["bias_log10_m_h"]:
            continue
        m = 10 ** np.asarray(r["bias_log10_m_h"])
        bv = np.asarray(r["bias_measured"])
        be = np.asarray(r["bias_err"])
        br = np.asarray(r["bias_tinker10"])
        mp = r["particle_mass_msun_h"]
        ok = m >= 25.0 * mp
        ax_top.errorbar(m[ok], bv[ok], yerr=be[ok], fmt=st["marker"], color=st["color"],
                        ms=st["ms"], mfc=st.get("mfc", st["color"]), alpha=st.get("alpha", 1.0),
                        label=st["label"], lw=0.9)
        ax_rat.errorbar(m[ok], bv[ok] / br[ok], yerr=be[ok] / br[ok],
                        fmt=st["marker"] + "-", color=st["color"], ms=st["ms"],
                        mfc=st.get("mfc", st["color"]), alpha=st.get("alpha", 1.0), lw=0.9)

    ax_top.set_xscale("log")
    ax_top.set_ylabel(r"Linear halo bias $b(M) = P_{hm} / P_{mm}$")
    ax_top.set_ylim(0.5, 9.0)
    ax_top.legend(fontsize=7.2, loc="upper left")
    ax_top.set_title(r"Large-scale halo bias ($k \leq 0.08\,h/\mathrm{Mpc}$)")
    ax_rat.set_xscale("log")
    ax_rat.set_xlim(2e12, 2.5e15)
    ax_rat.set_ylim(0.7, 1.3)
    ax_rat.set_xlabel(r"$M_{200m}\;[h^{-1}M_\odot]$")
    ax_rat.set_ylabel(r"Ratio to Tinker (2010)")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {fig_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-json", type=Path, default=RESULTS / "halos_validation.json")
    p.add_argument("--out-fig", type=Path, default=FIGURES / "halos_validation.png")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    if args.plot_only:
        data = json.loads(args.out_json.read_text())
        plot_validation(data, args.out_fig)
        return

    k_grid = jnp.geomspace(1e-4, 20.0, 2048)
    pk0 = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))
    bg = nbody.background(COSMO)
    out = {"cosmology": dict(omega_m=COSMO.omega_m, omega_b=COSMO.omega_b, h=H, sigma_8=COSMO.sigma_8, n_s=COSMO.n_s),
           "n": args.n, "runs": {}}

    # 1. 512^3 in 1000 Mpc/h (emulator + PM at z = 0 and z = 0.5)
    box_1000 = 1000.0 / H
    lat_1000 = jax.random.normal(jax.random.key(args.seed), (args.n,) * 3, dtype=jnp.float32)
    delta_1000 = jax.jit(lambda l: nbody.linear_field(l, box_1000, k_grid, pk0))(lat_1000)
    psi1_1000, _ = jax.jit(lambda d: nbody.lpt(d, box_1000))(delta_1000)
    q_1000 = np.asarray(nbody._lattice(args.n, box_1000, jnp.float32).reshape(-1, 3))
    edges_1000 = np.linspace(12.9, 15.3, 17)

    emu_fn = jax.jit(lambda p, d1: nbody.emulator_displacement(p, COSMO.omega_m, d1, box_size=box_1000, h=H, tile=args.tile))
    for z in (0.0, 0.5):
        a = 1.0 / (1.0 + z)
        d1 = bg.at(bg.d1, jnp.asarray(a))
        t0 = time.perf_counter()
        psi = np.asarray(jax.block_until_ready(emu_fn(psi1_1000, d1))).reshape(-1, 3)
        x_emu = q_1000 + psi
        t_dyn = time.perf_counter() - t0
        t0 = time.perf_counter()
        cat = halos.find_halos(x_emu, COSMO, box_size=box_1000, z=z, min_particles=20, backend="auto")
        t_fof = time.perf_counter() - t0
        key = f"emu_1000_z{z:g}"
        rec = measure_hmf_and_bias(x_emu, cat, box_1000, H, edges_1000)
        rec.update(dynamics_s=t_dyn, halo_finder_s=t_fof, model="emulator")
        out["runs"][key] = rec
        print(f"{key}: {cat.size:,} halos, dyn={t_dyn:.1f}s, fof+so={t_fof:.1f}s", flush=True)
        del psi, x_emu

        if z == 0.0:
            t0 = time.perf_counter()
            x_pm, _ = jax.jit(lambda d: nbody.pm_particles(COSMO, d, box_size=box_1000, a_final=a, a_init=0.05,
                                                           n_steps=args.steps, mesh_factor=2, neutrinos=False))(delta_1000)
            x_pm = np.asarray(jax.block_until_ready(x_pm))
            t_dyn = time.perf_counter() - t0
            t0 = time.perf_counter()
            cat_pm = halos.find_halos(x_pm, COSMO, box_size=box_1000, z=z, min_particles=20, backend="auto")
            t_fof = time.perf_counter() - t0
            key_pm = f"pm_1000_z{z:g}"
            rec_pm = measure_hmf_and_bias(x_pm, cat_pm, box_1000, H, edges_1000)
            rec_pm.update(dynamics_s=t_dyn, halo_finder_s=t_fof, model="pm")
            out["runs"][key_pm] = rec_pm
            print(f"{key_pm}: {cat_pm.size:,} halos, dyn={t_dyn:.1f}s, fof+so={t_fof:.1f}s", flush=True)
            del x_pm

    del delta_1000, psi1_1000, q_1000

    # 2. 512^3 in 500 Mpc/h (PM at z = 0 and z = 0.5, resolving down to 10^12.3 Msun/h)
    box_500 = 500.0 / H
    lat_500 = jax.random.normal(jax.random.key(args.seed + 1), (args.n,) * 3, dtype=jnp.float32)
    delta_500 = jax.jit(lambda l: nbody.linear_field(l, box_500, k_grid, pk0))(lat_500)
    edges_500 = np.linspace(12.2, 14.8, 17)
    for z in (0.0, 0.5):
        a = 1.0 / (1.0 + z)
        t0 = time.perf_counter()
        x_pm, _ = jax.jit(lambda d: nbody.pm_particles(COSMO, d, box_size=box_500, a_final=a, a_init=0.05,
                                                       n_steps=args.steps, mesh_factor=2, neutrinos=False))(delta_500)
        x_pm = np.asarray(jax.block_until_ready(x_pm))
        t_dyn = time.perf_counter() - t0
        t0 = time.perf_counter()
        cat = halos.find_halos(x_pm, COSMO, box_size=box_500, z=z, min_particles=20, backend="auto")
        t_fof = time.perf_counter() - t0
        key = f"pm_500_z{z:g}"
        rec = measure_hmf_and_bias(x_pm, cat, box_500, H, edges_500)
        rec.update(dynamics_s=t_dyn, halo_finder_s=t_fof, model="pm")
        out["runs"][key] = rec
        print(f"{key}: {cat.size:,} halos, dyn={t_dyn:.1f}s, fof+so={t_fof:.1f}s", flush=True)
        del x_pm

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    plot_validation(out, args.out_fig)


if __name__ == "__main__":
    main()
