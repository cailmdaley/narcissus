"""Analyze faint-star aureole + uberseg metacalibration results and make the 3-panel figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

RES_PATH = Path("/Users/cm280186/Documents/work/narcissus-faint-star-aureoles/validation/results/faint_star_aureoles.json")
OUT_SUMMARY = Path("/Users/cm280186/Documents/work/narcissus-faint-star-aureoles/validation/results/faint_star_aureoles_summary.json")
FIG_PATH = Path("/Users/cm280186/Documents/work/narcissus-faint-star-aureoles/validation/faint_star_aureoles/faint_star_aureoles_uberseg.png")
MPL_STYLE = Path("/Users/cm280186/Documents/work/narcissus-faint-star-aureoles/docs/assets/narcissus.mplstyle")

THETAS = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]
SIM_MAGS = [17.75, 18.25, 19.00, 20.00]
BIN_MAGS = [17.75, 18.25, 18.75, 19.25, 19.75, 20.25]


def get_star_densities_per_arcsec2() -> dict[str, dict[float, float]]:
    """Exact Gaia DR3 densities [stars / arcsec^2] per 0.5-mag bin centered on BIN_MAGS."""
    t_all = pq.read_table(
        "/Users/cm280186/data/public/gaia/dr3/lsx_stars_hiding_patches.parquet",
        columns=["b", "phot_g_mean_mag"],
    )
    g_all = t_all["phot_g_mean_mag"].to_numpy()
    b_all = np.abs(t_all["b"].to_numpy())
    out = {}
    for label, bmask, anchor_deg2 in [
        ("highb", b_all > 60.0, 119.6),
        ("lowb", (b_all >= 30.0) & (b_all <= 40.0), 468.9),
    ]:
        n0 = np.sum(bmask & (g_all > 17.5) & (g_all <= 18.0))
        d = {}
        for m in BIN_MAGS:
            lo, hi = m - 0.25, m + 0.25
            n = np.sum(bmask & (g_all > lo) & (g_all <= hi))
            dens_deg2 = anchor_deg2 * (n / n0)
            d[m] = float(dens_deg2 / (3600.0 ** 2))
        out[label] = d
    return out


def avg_pair(res: dict, k0: str, k45: str, m_iso: float, use_tot: bool = False) -> dict | None:
    r0, r45 = res.get(k0), res.get(k45)
    if r0 is None or r45 is None or r0.get("failed") or r45.get("failed"):
        return None
    mkey = "m_tot" if use_tot else "m_rg"
    return {
        "dm": 0.5 * (r0[mkey] + r45[mkey]) - m_iso,
        "dm_err": 0.5 * np.hypot(r0["m_rg_err"], r45["m_rg_err"]),
        "dm_0": r0[mkey] - m_iso,
        "dm_45": r45[mkey] - m_iso,
        "gamma_t": 0.5 * (r0["gamma_t"] + r45["gamma_t"]),
        "gamma_t_err": 0.5 * np.hypot(r0["gamma_t_err"], r45["gamma_t_err"]),
        "gamma_x": 0.5 * (r0["gamma_x"] + r45["gamma_x"]),
        "gamma_x_err": 0.5 * np.hypot(r0["gamma_x_err"], r45["gamma_x_err"]),
        "f_pass": 0.5 * (r0["f_pass"] + r45["f_pass"]),
        "R_g": 0.5 * (r0["R_g"] + r45["R_g"]),
        "R_s": 0.5 * (r0["R_s"] + r45["R_s"]),
    }


def integrate_annuli(thetas: list[float], vals: list[float], f_pass: list[float], dens_per_as2: float) -> float:
    th = np.asarray(thetas, float)
    y = 2.0 * np.pi * th * np.asarray(f_pass, float) * np.asarray(vals, float)
    return float(dens_per_as2 * np.trapz(y, th))


def main():
    with open(RES_PATH) as f:
        res = json.load(f)

    m_iso = res["iso_fwhm0.70"]["m_rg"]
    m_iso_g2 = res["iso_fwhm0.70_g2"]["m_rg"]
    m_iso_noisy_rg = res["iso_noisy"]["m_rg"]
    m_iso_noisy_tot = res["iso_noisy"]["m_tot"]
    print(f"Isolated baselines m_rg (x10^-3): "
          f"f0.70 g1={m_iso*1e3:+.3f}+-{res['iso_fwhm0.70']['m_rg_err']*1e3:.3f} (Rs={res['iso_fwhm0.70']['R_s']:+.4f}, fpass={res['iso_fwhm0.70']['f_pass']:.3f}), "
          f"g2={m_iso_g2*1e3:+.3f}, f0.55={res['iso_fwhm0.55']['m_rg']*1e3:+.3f}, "
          f"f0.90={res['iso_fwhm0.90']['m_rg']*1e3:+.3f}")
    print(f"Isolated noisy (600 gals, x10^-3): m_rg={m_iso_noisy_rg*1e3:+.2f}+-{res['iso_noisy']['m_rg_err']*1e3:.2f}, "
          f"m_tot={m_iso_noisy_tot*1e3:+.2f}, Rs={res['iso_noisy']['R_s']:+.4f}, fpass={res['iso_noisy']['f_pass']:.3f}")

    # 1. Print r_star = 17.75 radial profile across models
    print("\n=== Radial profile at r_star = 17.75 (Delta m_rg in 10^-3, gamma_t in 10^-3) ===")
    print(f"{'th_as':>5} | {'comp65':>8} {'empSm':>8} {'rac23':>8} {'diff_emp':>8} {'diff_rac':>8} | "
          f"{'gt_c65':>7} {'gt_emp':>7} {'gt_rac':>7} {'gx_rac':>7} | {'fpass':>5}")
    radial_r1775 = {}
    for th in THETAS:
        c65 = avg_pair(res, f"compact_65_m17.75_th{th:.1f}_phi0_ub", f"compact_65_m17.75_th{th:.1f}_phi45_ub", m_iso)
        emp = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0_ub", f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45_ub", m_iso)
        rac = avg_pair(res, f"megacam_racine_m17.75_th{th:.1f}_phi0_ub", f"megacam_racine_m17.75_th{th:.1f}_phi45_ub", m_iso)
        if not (c65 and emp and rac):
            continue
        radial_r1775[th] = {
            "c65_dm": c65["dm"] * 1e3, "emp_dm": emp["dm"] * 1e3, "rac_dm": rac["dm"] * 1e3,
            "diff_emp": (emp["dm"] - c65["dm"]) * 1e3, "diff_rac": (rac["dm"] - c65["dm"]) * 1e3,
            "gt_c65": c65["gamma_t"] * 1e3, "gt_emp": emp["gamma_t"] * 1e3, "gt_rac": rac["gamma_t"] * 1e3,
            "gx_rac": rac["gamma_x"] * 1e3, "f_pass": rac["f_pass"],
        }
        print(f"{th:5.1f} | {c65['dm']*1e3:+8.2f} {emp['dm']*1e3:+8.2f} {rac['dm']*1e3:+8.2f} "
              f"{(emp['dm']-c65['dm'])*1e3:+8.2f} {(rac['dm']-c65['dm'])*1e3:+8.2f} | "
              f"{c65['gamma_t']*1e3:+7.2f} {emp['gamma_t']*1e3:+7.2f} {rac['gamma_t']*1e3:+7.2f} "
              f"{rac['gamma_x']*1e3:+7.3f} | {rac['f_pass']:5.2f}")

    # 2. No-uberseg vs uberseg comparison at r_star = 17.75
    print("\n=== Uberseg vs No-uberseg at r_star = 17.75 (Delta m_rg in 10^-3) ===")
    noub_summary = {}
    for th in (2.5, 3.0, 4.0, 5.0, 6.0):
        c_ub = avg_pair(res, f"compact_65_m17.75_th{th:.1f}_phi0_ub", f"compact_65_m17.75_th{th:.1f}_phi45_ub", m_iso)
        e_ub = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0_ub", f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45_ub", m_iso)
        r_ub = avg_pair(res, f"megacam_racine_m17.75_th{th:.1f}_phi0_ub", f"megacam_racine_m17.75_th{th:.1f}_phi45_ub", m_iso)
        c_no = avg_pair(res, f"compact_65_m17.75_th{th:.1f}_phi0_noub", f"compact_65_m17.75_th{th:.1f}_phi45_noub", m_iso)
        e_no = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0_noub", f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45_noub", m_iso)
        r_no = avg_pair(res, f"megacam_racine_m17.75_th{th:.1f}_phi0_noub", f"megacam_racine_m17.75_th{th:.1f}_phi45_noub", m_iso)
        if all((c_ub, e_ub, r_ub, c_no, e_no, r_no)):
            noub_summary[th] = {
                "ub_c65": c_ub["dm"] * 1e3, "ub_emp": e_ub["dm"] * 1e3, "ub_rac": r_ub["dm"] * 1e3,
                "no_c65": c_no["dm"] * 1e3, "no_emp": e_no["dm"] * 1e3, "no_rac": r_no["dm"] * 1e3,
            }
            print(f"  th={th:4.1f}\": ub(c65={c_ub['dm']*1e3:+7.2f}, emp={e_ub['dm']*1e3:+7.2f}, rac={r_ub['dm']*1e3:+7.2f}) | "
                  f"NO-ub(c65={c_no['dm']*1e3:+8.2f}, emp={e_no['dm']*1e3:+8.2f}, rac={r_no['dm']*1e3:+8.2f})")

    # 3. Diffraction spikes (megacam_emp_full) at r_star = 17.75
    print("\n=== Diffraction spikes (megacam_emp_full) at r_star = 17.75 (x10^-3) ===")
    spike_summary = {}
    for th in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0):
        p0_g1 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi0_g1_ub")
        p15_g1 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi15_g1_ub")
        p45_g1 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi45_g1_ub")
        p0_g2 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi0_g2_ub")
        p45_g2 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi45_g2_ub")
        sm_av = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0_ub", f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45_ub", m_iso)
        if all(x and not x.get("failed") for x in (p0_g1, p15_g1, p45_g1, p0_g2, p45_g2)) and sm_av:
            dm_az = (p0_g1["m_rg"] - m_iso) / 6.0 + (p15_g1["m_rg"] - m_iso) / 2.0 + (p45_g1["m_rg"] - m_iso) / 3.0
            m1_m2_on = (p0_g1["m_rg"] - m_iso) - (p0_g2["m_rg"] - m_iso_g2)
            m1_m2_off = (p45_g1["m_rg"] - m_iso) - (p45_g2["m_rg"] - m_iso_g2)
            spike_summary[th] = {
                "dm_onspike_g1": (p0_g1["m_rg"] - m_iso) * 1e3,
                "dm_onspike_g2": (p0_g2["m_rg"] - m_iso_g2) * 1e3,
                "dm_offspike_g1": (p45_g1["m_rg"] - m_iso) * 1e3,
                "dm_az": dm_az * 1e3,
                "dm_smooth": sm_av["dm"] * 1e3,
                "m1_m2_onspike": m1_m2_on * 1e3,
                "m1_m2_off": m1_m2_off * 1e3,
                "gt_onspike": p0_g1["gamma_t"] * 1e3,
                "gt_offspike": p45_g1["gamma_t"] * 1e3,
            }
            print(f"  th={th:4.1f}\": on-spike(g1={spike_summary[th]['dm_onspike_g1']:+7.2f}, g2={spike_summary[th]['dm_onspike_g2']:+7.2f}, "
                  f"m1-m2={m1_m2_on*1e3:+7.2f}, gt={p0_g1['gamma_t']*1e3:+7.2f}) | "
                  f"az={dm_az*1e3:+7.2f} vs smooth={sm_av['dm']*1e3:+7.2f}")

    # 4. Paired-noise (fixnoise=True, 600 gals) vs Noiseless
    print("\n=== Paired-noise (fixnoise=True, 600 gals) vs Noiseless at r_star = 17.75 (x10^-3) ===")
    noisy_checks = []
    for model in ("compact_65", "megacam_emp_smooth", "megacam_emp_full", "megacam_racine"):
        for th in (2.5, 4.0, 6.0):
            rn_rg = avg_pair(res, f"noisy_{model}_m17.75_th{th:.1f}_phi0_ub",
                             f"noisy_{model}_m17.75_th{th:.1f}_phi45_ub", m_iso_noisy_rg, use_tot=False)
            rn_tot = avg_pair(res, f"noisy_{model}_m17.75_th{th:.1f}_phi0_ub",
                              f"noisy_{model}_m17.75_th{th:.1f}_phi45_ub", m_iso_noisy_tot, use_tot=True)
            if model == "megacam_emp_full":
                rl = avg_pair(res, f"{model}_m17.75_th{th:.1f}_phi0_g1_ub",
                              f"{model}_m17.75_th{th:.1f}_phi45_g1_ub", m_iso)
            else:
                rl = avg_pair(res, f"{model}_m17.75_th{th:.1f}_phi0_ub",
                              f"{model}_m17.75_th{th:.1f}_phi45_ub", m_iso)
            if rn_rg and rn_tot and rl:
                noisy_checks.append({
                    "model": model, "th": th,
                    "dm_noisy_rg": rn_rg["dm"] * 1e3, "dm_noisy_err": rn_rg["dm_err"] * 1e3,
                    "dm_noisy_tot": rn_tot["dm"] * 1e3, "dm_noiseless": rl["dm"] * 1e3,
                    "gt_noisy": rn_rg["gamma_t"] * 1e3, "gt_noiseless": rl["gamma_t"] * 1e3,
                })
                print(f"  {model:18s} th={th:.1f}\": noisy_rg={rn_rg['dm']*1e3:+7.2f}+-{rn_rg['dm_err']*1e3:4.2f}, "
                      f"noisy_tot={rn_tot['dm']*1e3:+7.2f} vs noiseless={rl['dm']*1e3:+7.2f} "
                      f"(gt: {rn_rg['gamma_t']*1e3:+6.2f} vs {rl['gamma_t']*1e3:+6.2f})")

    # 5. Seeing sensitivity at r_star = 17.75
    print("\n=== Seeing sensitivity at r_star = 17.75 (Delta m_diff = extended - compact_65, x10^-3) ===")
    seeing_summary = {}
    for fwhm in (0.55, 0.70, 0.90):
        m0 = res[f"iso_fwhm{fwhm:.2f}"]["m_rg"]
        sfx = "" if fwhm == 0.70 else f"_fwhm{fwhm:.2f}"
        parts = []
        seeing_summary[fwhm] = {}
        for th in (2.5, 4.0, 6.0):
            c65 = avg_pair(res, f"compact_65_m17.75_th{th:.1f}_phi0{sfx}_ub", f"compact_65_m17.75_th{th:.1f}_phi45{sfx}_ub", m0)
            emp = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0{sfx}_ub", f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45{sfx}_ub", m0)
            rac = avg_pair(res, f"megacam_racine_m17.75_th{th:.1f}_phi0{sfx}_ub", f"megacam_racine_m17.75_th{th:.1f}_phi45{sfx}_ub", m0)
            if c65 and emp and rac:
                seeing_summary[fwhm][th] = {"emp_diff": (emp["dm"] - c65["dm"]) * 1e3, "rac_diff": (rac["dm"] - c65["dm"]) * 1e3}
                parts.append(f"th={th:.1f}\": emp-c65={(emp['dm']-c65['dm'])*1e3:+.2f}, rac-c65={(rac['dm']-c65['dm'])*1e3:+.2f}")
        print(f"  FWHM={fwhm:.2f}\": " + " | ".join(parts))

    # 6. Survey-wide integration over 17.5 < r <= 20.5 (all 6 half-mag bins)
    # Map each half-mag bin to its simulated magnitude (exact for 17.75, 18.25; flux-interpolated from 19.00 & 20.00)
    dens = get_star_densities_per_arcsec2()
    budget = {"highb": {}, "lowb": {}}
    print("\n=== Survey-wide UNIONS shear bias budget (17.5 < r <= 20.5, theta in [2\", 12\"], x10^-3) ===")

    def get_annular_integral_for_mag(model: str, target_mag: float, th_lo: float = 2.0, th_hi: float = 12.0) -> float:
        # Pick nearest simulated mag and scale smoothly by flux ratio if between simulated mags
        # (Exact at 17.75 and 18.25; 18.75 & 19.25 use 19.00 scaled by 10^(-0.4*(m-19.00)); 19.75 & 20.25 use 20.00)
        if target_mag in SIM_MAGS:
            ref_m = target_mag
            scale = 1.0
        elif target_mag in (18.75, 19.25):
            ref_m = 19.00
            scale = 10.0 ** (-0.4 * (target_mag - ref_m))
        else:
            ref_m = 20.00
            scale = 10.0 ** (-0.4 * (target_mag - ref_m))
        ths_ok, dms_ok, fps_ok = [], [], []
        for th in THETAS:
            if not (th_lo <= th <= th_hi):
                continue
            p = avg_pair(res, f"{model}_m{ref_m:.2f}_th{th:.1f}_phi0_ub", f"{model}_m{ref_m:.2f}_th{th:.1f}_phi45_ub", m_iso)
            if p:
                ths_ok.append(th)
                dms_ok.append(p["dm"] * scale)
                fps_ok.append(p["f_pass"])
        return integrate_annuli(ths_ok, dms_ok, fps_ok, 1.0)  # per unit density

    for bkey in ("highb", "lowb"):
        for model in ("compact_65", "megacam_emp_smooth", "megacam_racine"):
            tot_dm = 0.0
            by_mag = {}
            by_th = {"2-3": 0.0, "3-5": 0.0, "5-8": 0.0, "8-12": 0.0}
            for mag in BIN_MAGS:
                val = dens[bkey][mag] * get_annular_integral_for_mag(model, mag, 2.0, 12.0)
                tot_dm += val
                by_mag[f"{mag:.2f}"] = val * 1e3
                for rname, lo, hi in [("2-3", 2.0, 3.0), ("3-5", 3.0, 5.0), ("5-8", 5.0, 8.0), ("8-12", 8.0, 12.0)]:
                    by_th[rname] += dens[bkey][mag] * get_annular_integral_for_mag(model, mag, lo, hi) * 1e3
            budget[bkey][model] = {"total_1e3": tot_dm * 1e3, "by_mag_1e3": by_mag, "by_th_1e3": by_th}

        diff_emp = budget[bkey]["megacam_emp_smooth"]["total_1e3"] - budget[bkey]["compact_65"]["total_1e3"]
        diff_rac = budget[bkey]["megacam_racine"]["total_1e3"] - budget[bkey]["compact_65"]["total_1e3"]

        # Diffraction-spike excess & m1 - m2 using exact angular spike width w_eff(theta) / theta
        # Spike cross has half-width w(r) = (2.82 + 0.015*r)*0.187" -> integral of (1+(x/w)^2)^-2 dx = (pi/4)*w
        # On [0, pi/4], exact angular fraction of spike peak is (pi/4 * w / theta) / (pi/4) = w / theta
        ths_s = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
        exc_1775, m1m2_1775, fps_1775 = [], [], []
        for th in ths_s:
            p0 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi0_g1_ub")
            p15 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi15_g1_ub")
            p45 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi45_g1_ub")
            p0_g2 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi0_g2_ub")
            p45_g2 = res.get(f"megacam_emp_full_m17.75_th{th:.1f}_phi45_g2_ub")
            sm_p = avg_pair(res, f"megacam_emp_smooth_m17.75_th{th:.1f}_phi0_ub",
                            f"megacam_emp_smooth_m17.75_th{th:.1f}_phi45_ub", m_iso)
            if all(x and not x.get("failed") for x in (p0, p15, p45, p0_g2, p45_g2)) and sm_p:
                r_px = th / 0.187
                w_as = (2.82 + 0.015 * r_px) * 0.187
                f_spk = min(1.0, w_as / th)
                # Isotropic spike excess: average of g1 and g2 on-spike minus smooth, times angular fraction f_spk
                dm_on_iso = 0.5 * ((p0["m_rg"] - m_iso) + (p0_g2["m_rg"] - m_iso_g2))
                exc_1775.append(f_spk * (dm_on_iso - sm_p["dm"]))
                # Cardinal m1 - m2 anisotropy: (m1 - m2) on-spike times angular fraction f_spk
                m1m2_on = (p0["m_rg"] - m_iso) - (p0_g2["m_rg"] - m_iso_g2)
                m1m2_1775.append(f_spk * m1m2_on)
                fps_1775.append(sm_p["f_pass"])
        # Flux-weighted sum of densities across 17.5-20.5 relative to r=17.75
        eff_dens_1775 = sum(dens[bkey][m] * (10.0 ** (-0.4 * (m - 17.75))) for m in BIN_MAGS)
        spike_excess = integrate_annuli(ths_s, exc_1775, fps_1775, eff_dens_1775) * 1e3
        spike_m1m2 = integrate_annuli(ths_s, m1m2_1775, fps_1775, eff_dens_1775) * 1e3

        # Extra models (compact_41, megacam_emp_p90, megacam_dusty) scaled from r=17.75
        extra_diffs = {}
        ths_e = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
        for emod in ("compact_41", "megacam_emp_p90", "megacam_dusty"):
            dv, fp = [], []
            for th in ths_e:
                pe = avg_pair(res, f"{emod}_m17.75_th{th:.1f}_phi0_ub", f"{emod}_m17.75_th{th:.1f}_phi45_ub", m_iso)
                pc = avg_pair(res, f"compact_65_m17.75_th{th:.1f}_phi0_ub", f"compact_65_m17.75_th{th:.1f}_phi45_ub", m_iso)
                if pe and pc:
                    dv.append(pe["dm"] - pc["dm"])
                    fp.append(pe["f_pass"])
            extra_diffs[emod] = integrate_annuli(ths_e, dv, fp, eff_dens_1775) * 1e3

        budget[bkey]["diff_emp_smooth_vs_c65_1e3"] = diff_emp
        budget[bkey]["diff_emp_full_vs_c65_1e3"] = diff_emp + spike_excess
        budget[bkey]["spike_excess_1e3"] = spike_excess
        budget[bkey]["spike_m1_minus_m2_1e3"] = spike_m1m2
        budget[bkey]["diff_racine_vs_c65_1e3"] = diff_rac
        budget[bkey]["extra_diffs_vs_c65_1e3"] = extra_diffs

        print(f"\n  [{bkey.upper()}] Total Delta m (17.5 < r <= 20.5, x10^-3):")
        print(f"    Narcissus compact_65 : {budget[bkey]['compact_65']['total_1e3']:+.3f}  (by th: { {k: round(v,3) for k,v in budget[bkey]['compact_65']['by_th_1e3'].items()} })")
        print(f"    MegaCam emp smooth   : {budget[bkey]['megacam_emp_smooth']['total_1e3']:+.3f}  -> diff vs c65 = {diff_emp:+.3f}  (by th: { {k: round(v,3) for k,v in budget[bkey]['megacam_emp_smooth']['by_th_1e3'].items()} })")
        print(f"    MegaCam emp + spikes : {budget[bkey]['megacam_emp_smooth']['total_1e3']+spike_excess:+.3f}  -> diff vs c65 = {diff_emp+spike_excess:+.3f} (spike={spike_excess:+.3f}, m1-m2={spike_m1m2:+.3f})")
        print(f"    MegaCam Racine 2.3   : {budget[bkey]['megacam_racine']['total_1e3']:+.3f}  -> diff vs c65 = {diff_rac:+.3f}  (by th: { {k: round(v,3) for k,v in budget[bkey]['megacam_racine']['by_th_1e3'].items()} })")
        print(f"    Extra diffs vs c65   : c41={extra_diffs['compact_41']:+.3f}, emp_p90={extra_diffs['megacam_emp_p90']:+.3f}, dusty={extra_diffs['megacam_dusty']:+.3f}")

    summary = {
        "m_iso_1e3": m_iso * 1e3,
        "m_iso_noisy_rg_1e3": m_iso_noisy_rg * 1e3,
        "m_iso_noisy_tot_1e3": m_iso_noisy_tot * 1e3,
        "radial_r1775": radial_r1775,
        "noub_r1775": noub_summary,
        "spike_r1775": spike_summary,
        "noisy_checks": noisy_checks,
        "seeing_r1775": seeing_summary,
        "budget": budget,
    }
    with open(OUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)

    # === 3-PANEL FIGURE ===
    if MPL_STYLE.exists():
        plt.style.use(str(MPL_STYLE))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), constrained_layout=True)

    # Panel A: Delta m(theta) at r_star = 17.75 (uberseg vs no-uberseg + noisy points)
    ax = axes[0]
    th_arr = np.array(THETAS)
    for mod, lab, col, ls, mk in [
        ("compact_65", r"Narcissus compact $65\times 65$", "#4c566a", "-", "o"),
        ("megacam_emp_smooth", "MegaCam 19-exp halo (med)", "#2e86ab", "-", "s"),
        ("megacam_racine", r"Racine/Sandin $\theta^{-2.3}$ aureole", "#d95f02", "-", "^"),
    ]:
        ys = [avg_pair(res, f"{mod}_m17.75_th{t:.1f}_phi0_ub", f"{mod}_m17.75_th{t:.1f}_phi45_ub", m_iso)["dm"] * 1e3 for t in THETAS]
        ax.plot(th_arr, ys, ls=ls, color=col, marker=mk, ms=4.5, lw=1.7, label=lab)
    th_sp = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
    y_sp = [(res[f"megacam_emp_full_m17.75_th{t:.1f}_phi0_g1_ub"]["m_rg"] - m_iso) * 1e3 for t in th_sp]
    y_sp2 = [(res[f"megacam_emp_full_m17.75_th{t:.1f}_phi0_g2_ub"]["m_rg"] - m_iso_g2) * 1e3 for t in th_sp]
    ax.plot(th_sp, y_sp, ls=":", color="#7b2cbf", marker="D", ms=3.8, lw=1.4, label=r"MegaCam on-spike ($m_1$, $\phi=0^\circ$)")
    ax.plot(th_sp, y_sp2, ls="-.", color="#7b2cbf", alpha=0.75, marker="v", ms=3.5, lw=1.3, label=r"MegaCam on-spike ($m_2$, $\phi=0^\circ$)")
    th_nu, y_nu = [], []
    for t in (2.5, 3.0, 4.0, 5.0, 6.0):
        p = avg_pair(res, f"megacam_racine_m17.75_th{t:.1f}_phi0_noub", f"megacam_racine_m17.75_th{t:.1f}_phi45_noub", m_iso)
        if p is not None:
            th_nu.append(t)
            y_nu.append(p["dm"] * 1e3)
    ax.plot(th_nu, y_nu, ls="--", color="#d95f02", alpha=0.65, marker="x", ms=5, lw=1.4, label=r"Racine $\theta^{-2.3}$ (no uberseg; fails $<4''$)")
    th_ny = [2.5, 4.0, 6.0]
    y_ny = [avg_pair(res, f"noisy_megacam_racine_m17.75_th{t:.1f}_phi0_ub", f"noisy_megacam_racine_m17.75_th{t:.1f}_phi45_ub", m_iso_noisy_rg)["dm"] * 1e3 for t in th_ny]
    y_ny_e = [avg_pair(res, f"noisy_megacam_racine_m17.75_th{t:.1f}_phi0_ub", f"noisy_megacam_racine_m17.75_th{t:.1f}_phi45_ub", m_iso_noisy_rg)["dm_err"] * 1e3 for t in th_ny]
    ax.errorbar(th_ny, y_ny, yerr=y_ny_e, fmt="o", mfc="none", mec="#111111", ecolor="#111111", ms=6.0, lw=1.2, zorder=6, label="Paired-noise 600-gal (Racine)")

    ax.axhline(0, color="#888888", lw=0.8)
    ax.axvline(5.4, color="#aa3333", lw=0.9, ls=":")
    ax.text(5.55, 210, r"$R_{\rm mask}(17.5)=5.4''$", fontsize=7.2, color="#aa3333", rotation=90, va="bottom")
    ax.set_xlabel(r"Star–galaxy separation $\theta$ [arcsec]")
    ax.set_ylabel(r"Per-galaxy shear bias $\Delta m$ [$10^{-3}$]")
    ax.set_title(r"A. Per-galaxy $\Delta m$ near $r_\star = 17.75$ star")
    ax.set_xlim(2.2, 12.5)
    ax.set_ylim(-240, 480)
    ax.legend(fontsize=6.5, loc="upper right", frameon=False)

    # Panel B: Stacked tangential shear gamma_t(theta)
    ax = axes[1]
    for mod, lab, col, ls, mk in [
        ("compact_65", r"Narcissus compact $65\times 65$ ($r_\star=17.75$)", "#4c566a", "-", "o"),
        ("megacam_emp_smooth", r"MegaCam 19-exp halo ($r_\star=17.75$)", "#2e86ab", "-", "s"),
        ("megacam_racine", r"Racine $\theta^{-2.3}$ aureole ($r_\star=17.75$)", "#d95f02", "-", "^"),
    ]:
        gt = [avg_pair(res, f"{mod}_m17.75_th{t:.1f}_phi0_ub", f"{mod}_m17.75_th{t:.1f}_phi45_ub", m_iso)["gamma_t"] * 1e3 for t in THETAS]
        ax.plot(th_arr, gt, ls=ls, color=col, marker=mk, ms=4.5, lw=1.7, label=lab)
    gt_1900 = [avg_pair(res, f"megacam_racine_m19.00_th{t:.1f}_phi0_ub", f"megacam_racine_m19.00_th{t:.1f}_phi45_ub", m_iso)["gamma_t"] * 1e3 for t in THETAS]
    ax.plot(th_arr, gt_1900, ls="--", color="#d95f02", marker="^", ms=3.5, lw=1.3, alpha=0.8, label=r"Racine $\theta^{-2.3}$ ($r_\star=19.00$)")
    gx_null = [avg_pair(res, f"megacam_racine_m17.75_th{t:.1f}_phi0_ub", f"megacam_racine_m17.75_th{t:.1f}_phi45_ub", m_iso)["gamma_x"] * 1e3 for t in THETAS]
    ax.plot(th_arr, gx_null, ls=":", color="#2a9d8f", lw=1.4, label=r"Cross-shear null $\gamma_\times$ ($r_\star=17.75$)")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xlabel(r"Star–galaxy separation $\theta$ [arcsec]")
    ax.set_ylabel(r"Mean tangential shear $\gamma_t$ [$10^{-3}$]")
    ax.set_title(r"B. Stacked $\gamma_t(\theta)$ around unmasked stars")
    ax.set_xlim(2.2, 12.5)
    ax.set_ylim(-75, 10)
    ax.legend(fontsize=6.8, loc="lower right", frameon=False)

    # Panel C: Survey-wide UNIONS budget
    ax = axes[2]
    cats = [
        "$G\\leq 17.5$\n(Run 4)",
        "17.5–20.5\ncomp 65",
        "$\\Delta$(Emp+Spk\n$-$ c65)",
        "$\\Delta$(Racine\n$-$ c65)",
        "$m_1 - m_2$\n(spikes)",
    ]
    hi_vals = [
        0.14,
        budget["highb"]["compact_65"]["total_1e3"],
        budget["highb"]["diff_emp_full_vs_c65_1e3"],
        budget["highb"]["diff_racine_vs_c65_1e3"],
        budget["highb"]["spike_m1_minus_m2_1e3"],
    ]
    lo_vals = [
        0.44,
        budget["lowb"]["compact_65"]["total_1e3"],
        budget["lowb"]["diff_emp_full_vs_c65_1e3"],
        budget["lowb"]["diff_racine_vs_c65_1e3"],
        budget["lowb"]["spike_m1_minus_m2_1e3"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, hi_vals, width=w, color="#2e86ab", label=r"High $|b|$ ($+68^\circ$, Pair 000)")
    ax.bar(x + w / 2, lo_vals, width=w, color="#d95f02", label=r"Low $|b|$ ($+34^\circ$ edge)")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.axhspan(-1.0, 1.0, color="#cccccc", alpha=0.25, label=r"$\pm 1\times 10^{-3}$ reference")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel(r"Survey-wide $\Delta m$ [$10^{-3}$]")
    ax.set_title("C. Survey-wide budget & Narcissus gap")
    ax.set_ylim(-1.38, 1.18)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False)

    fig.savefig(FIG_PATH, dpi=220)
    print(f"\nSaved figure to {FIG_PATH}")


if __name__ == "__main__":
    main()
