"""Compare and plot the 512^3 GPU sub-grid lightcone models against Takahashi et al. (2017).

Computes raw and exact shot-noise-subtracted convergence power spectra, skewness (S3),
excess kurtosis (K4), and peak counts (nu >= 3 at 5') for PM, PM+PGD (free and bounded),
and the N-body emulator at both `nside_paint = 1024` and `2048` against Takahashi `r000`
passed through the matching painting transfer kernel.

Writes `validation/results/subgrid_validation.json` and `docs/figures/nbody_subgrid.png`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_nbody as vn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ["NBODY_WORK"])
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

NSIDE = vn.NSIDE  # 1024
LMAX = vn.LMAX  # 2048
H = vn.H  # 0.7
CHI_EDGES = vn.CHI_EDGES
ELL_EDGES = vn.ELL_EDGES
PEAK_NU = vn.PEAK_NU
SCALES = ("2arcmin", "5arcmin", "10arcmin")

MODEL_SPECS = [
    ("pm-n512-L1000-ns2048", "PM (2x mesh)", 2048, "C0"),
    ("pgd-n512-L1000-ns2048", "PM + PGD (free)", 2048, "C1"),
    ("pgd-small-n512-L1000-ns2048", r"PM + PGD ($k_l \geq 0.3\,h$/Mpc)", 2048, "C3"),
    ("emulator-n512-L1000-ns2048", "Emulator (node / 2 shells)", 2048, "C2"),
    ("pm-n512-L1000-ns1024", "PM (nside 1024)", 1024, "C0"),
    ("pgd-n512-L1000-ns1024", "PM + PGD free (nside 1024)", 1024, "C1"),
    ("pgd-small-n512-L1000-ns1024", "PM + PGD bounded (nside 1024)", 1024, "C3"),
    ("emulator-n512-L1000-ns1024", "Emulator (nside 1024)", 1024, "C2"),
]


def _smooth(x: np.ndarray, width: int = 101) -> np.ndarray:
    return np.convolve(np.pad(x, width // 2, mode="edge"), np.ones(width) / width, mode="valid")


def _window_and_transfer(nside_paint: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(bilinear_window_sq, transfer_vs_ref)` on `0 .. LMAX`."""
    if nside_paint == 2048:
        w = np.load(WORK / "diag" / "window.npz")
        bil = _smooth(w["bilinear2048"])[: LMAX + 1]
        ngp = _smooth(w["ngp4096"])[: LMAX + 1]
    else:
        w = np.load(WORK / "diag" / f"window{nside_paint}.npz")
        bil = _smooth(w["bilinear"])[: LMAX + 1]
        ngp = _smooth(w["ngp4096"])[: LMAX + 1]
    ratio = bil / ngp
    ratio[:2] = 1.0
    bil[:2] = 1.0
    return bil, np.sqrt(ratio)


def _shot_noise_cl(n: int, box_mpc_h: float, weights: np.ndarray, bil_w2: np.ndarray, n_shells: int) -> np.ndarray:
    """Exact convergence shot noise `sum_i w_i^2 (4 pi / N_i) W_bilinear(ell)^2`."""
    n_bar = n**3 / (box_mpc_h / H) ** 3
    n_shell = n_bar * (4.0 * np.pi / 3.0) * (CHI_EDGES[1 : n_shells + 1] ** 3 - CHI_EDGES[:n_shells] ** 3)
    w_use = weights[:n_shells]
    amp = float(np.sum(w_use**2 * (4.0 * np.pi / n_shell)))
    return amp * bil_w2


def _shell_shot_cl(n: int, box_mpc_h: float, s: int, bil_w2: np.ndarray) -> np.ndarray:
    n_bar = n**3 / (box_mpc_h / H) ** 3
    n_s = n_bar * (4.0 * np.pi / 3.0) * (CHI_EDGES[s + 1] ** 3 - CHI_EDGES[s] ** 3)
    return (4.0 * np.pi / n_s) * bil_w2


def _binned(cl: np.ndarray) -> np.ndarray:
    ell = np.arange(len(cl))
    return np.array([np.mean(cl[(ell >= lo) & (ell < hi)]) for lo, hi in zip(ELL_EDGES[:-1], ELL_EDGES[1:])])


def _map_stats(m: np.ndarray, sigma_ref: float, neighbours: np.ndarray) -> dict:
    x = m - m.mean()
    var = float(np.mean(x**2))
    std = float(np.sqrt(var))
    # Reduced skewness S3 (as in validate_nbody.py), dimensionless skewness gamma1, excess kurtosis gamma2
    s3_red = float(np.mean(x**3) / var**2)
    skew = float(np.mean(x**3) / std**3)
    kurt = float(np.mean(x**4) / var**2 - 3.0)
    peaks, _ = vn._extrema(m, neighbours)
    pk_hist = np.histogram(m[peaks] / sigma_ref, PEAK_NU)[0]
    return dict(var=var, s3=s3_red, skew=skew, kurt=kurt, peaks=pk_hist.tolist())


def _analyze_kappa(kappa: np.ndarray, beams: dict, neighbours: np.ndarray,
                   sigma_refs: dict | None = None, transfer: np.ndarray | None = None) -> tuple[dict, dict]:
    alm = hp.map2alm(kappa, lmax=LMAX, iter=1)
    if transfer is not None:
        alm = hp.almxfl(alm, transfer)
    cl = hp.alm2cl(alm)
    out = {"cl": _binned(cl).tolist()}
    sigs = {} if sigma_refs is None else dict(sigma_refs)
    for th, b in beams.items():
        key = f"{th:g}arcmin"
        m = hp.alm2map(hp.almxfl(alm, b), NSIDE, lmax=LMAX)
        if key not in sigs:
            sigs[key] = float(np.std(m))
        out[key] = _map_stats(m, sigs[key], neighbours)
    return out, sigs


def main() -> None:
    npix = 12 * NSIDE**2
    neighbours = hp.get_all_neighbours(NSIDE, np.arange(npix)).astype(np.int32)
    beams = {th: hp.gauss_beam(np.radians(th / 60.0), lmax=LMAX) for th in (2.0, 5.0, 10.0)}
    weights_by_survey = {
        sname: vn._born_weights(np.array([CHI_EDGES[s["edge"]]]))[0]
        for sname, s in vn.SURVEYS.items()
    }
    truth_shells = np.load(WORK / "truth" / f"takahashi_r000_nside{NSIDE}.npy", mmap_mode="r")

    # Compute reference stats for both painting kernels (nside 1024 and 2048)
    refs: dict[int, dict] = {}
    win_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for npaint in (2048, 1024):
        bil, tr = _window_and_transfer(npaint)
        win_cache[npaint] = (bil, tr)
        ref_entry = {"shell_cl": {}, "kappa": {}, "sigma_refs": {}}
        for s in (2, 5, 9, 15):
            cl_s = hp.anafast(np.asarray(truth_shells[s], dtype=np.float64), lmax=LMAX, iter=1) * tr**2
            ref_entry["shell_cl"][str(s)] = _binned(cl_s).tolist()
        for sname, w in weights_by_survey.items():
            kap = np.tensordot(w, np.asarray(truth_shells, dtype=np.float64), axes=(0, 0))
            kstat, sigs = _analyze_kappa(kap, beams, neighbours, sigma_refs=None, transfer=tr)
            ref_entry["kappa"][sname] = kstat
            ref_entry["sigma_refs"][sname] = sigs
        refs[npaint] = ref_entry
        print(f"Reference r000 (transfer nside={npaint}) ready", flush=True)

    ell = np.sqrt(ELL_EDGES[:-1] * ELL_EDGES[1:])
    nu_c = 0.5 * (PEAK_NU[1:] + PEAK_NU[:-1])

    summary = {"ell": ell.tolist(), "models": {}}
    plot_data: dict[str, dict] = {}

    for name, label, npaint, col in MODEL_SPECS:
        files = sorted((WORK / "models").glob(f"{name}_seed*_nside{NSIDE}.npy"))
        if not files:
            continue
        timing_f = WORK / "models" / f"{name}_timing.json"
        timing = json.loads(timing_f.read_text()) if timing_f.exists() else {}
        n_part = int(timing.get("n", 512))
        box_h = float(timing.get("box_mpc_h", 1000.0))
        n_sh = int(timing.get("n_shells", 16))
        bil, _ = win_cache[npaint]
        ref = refs[npaint]

        recs = []
        for f in files:
            shells = np.load(f, mmap_mode="r")
            rec = {"shell_cl": {}, "kappa": {}}
            for s in (2, 5, 9, 15):
                if s >= n_sh:
                    continue
                cl_s = hp.anafast(np.asarray(shells[s], dtype=np.float64), lmax=LMAX, iter=1)
                shot_s = _shell_shot_cl(n_part, box_h, s, bil)
                rec["shell_cl"][str(s)] = dict(raw=_binned(cl_s).tolist(), sub=_binned(cl_s - shot_s).tolist())
            for sname, w in weights_by_survey.items():
                kap = np.tensordot(w, np.asarray(shells, dtype=np.float64), axes=(0, 0))
                kstat, _ = _analyze_kappa(kap, beams, neighbours, sigma_refs=ref["sigma_refs"][sname])
                shot_k = _shot_noise_cl(n_part, box_h, w, bil, n_sh)
                kstat["cl_sub"] = (np.asarray(kstat["cl"]) - _binned(shot_k)).tolist()
                kstat["shot_frac_at"] = {
                    str(L): float(np.interp(L, ell, _binned(shot_k) / np.asarray(ref["kappa"][sname]["cl"])))
                    for L in (455, 911, 1447)
                }
                rec["kappa"][sname] = kstat
            recs.append(rec)
            print(f"Analyzed {f.name}", flush=True)

        entry = {"label": label, "nside_paint": npaint, "n_seeds": len(recs), "timing": timing, "surveys": {}, "shells": {}}
        for sname in vn.SURVEYS:
            cl_ref = np.asarray(ref["kappa"][sname]["cl"])
            cl_raw = np.mean([r["kappa"][sname]["cl"] for r in recs], axis=0)
            cl_sub = np.mean([r["kappa"][sname]["cl_sub"] for r in recs], axis=0)
            rat_raw = cl_raw / cl_ref
            rat_sub = cl_sub / cl_ref
            pk_ref = np.asarray(ref["kappa"][sname]["5arcmin"]["peaks"])
            pk_mod = np.mean([r["kappa"][sname]["5arcmin"]["peaks"] for r in recs], axis=0)
            entry["surveys"][sname] = dict(
                cl_ratio_raw=rat_raw.tolist(),
                cl_ratio_sub=rat_sub.tolist(),
                cl_ratio_raw_at={str(L): float(np.interp(L, ell, rat_raw)) for L in (227, 455, 911, 1447)},
                cl_ratio_sub_at={str(L): float(np.interp(L, ell, rat_sub)) for L in (227, 455, 911, 1447)},
                shot_frac_at=recs[0]["kappa"][sname]["shot_frac_at"],
                s3_ratio={k: float(np.mean([r["kappa"][sname][k]["s3"] for r in recs]) / ref["kappa"][sname][k]["s3"]) for k in SCALES},
                skew_ratio={k: float(np.mean([r["kappa"][sname][k]["skew"] for r in recs]) / ref["kappa"][sname][k]["skew"]) for k in SCALES},
                kurt_ratio={k: float(np.mean([r["kappa"][sname][k]["kurt"] for r in recs]) / ref["kappa"][sname][k]["kurt"]) for k in SCALES},
                high_peaks_ratio_5arcmin=float(pk_mod[nu_c >= 3].sum() / pk_ref[nu_c >= 3].sum()),
                peaks_5arcmin=pk_mod.tolist(),
                peaks_ref_5arcmin=pk_ref.tolist(),
            )
        for s in ("2", "5", "9", "15"):
            if s not in recs[0]["shell_cl"]:
                continue
            ref_s = np.asarray(ref["shell_cl"][s])
            raw_s = np.mean([r["shell_cl"][s]["raw"] for r in recs], axis=0) / ref_s
            sub_s = np.mean([r["shell_cl"][s]["sub"] for r in recs], axis=0) / ref_s
            entry["shells"][s] = dict(
                cl_ratio_raw=raw_s.tolist(),
                cl_ratio_sub=sub_s.tolist(),
                cl_ratio_sub_at={str(L): float(np.interp(L, ell, sub_s)) for L in (227, 455, 911, 1447)},
            )
        summary["models"][name] = entry
        plot_data[name] = dict(entry=entry, col=col, label=label, npaint=npaint)

    # Box power spectrum summary
    box_f = ROOT / "validation" / "results" / "subgrid_emulator_box.json"
    emubox = json.loads(box_f.read_text()) if box_f.exists() else None
    if emubox is not None:
        k = np.asarray(emubox["k_mpc"])
        summary["emulator_box"] = {
            z: {
                c: {f"{kk:g}": float(np.interp(kk, k / 0.6711, np.asarray(emubox[z][c]) / np.asarray(emubox[z]["mead2020"])))
                    for kk in (0.1, 0.3, 0.5, 1.0, 1.5)}
                for c in ("emulator", "pm2", "lpt", "takahashi")
            }
            for z in ("z0", "z0.5", "z1")
        }
    for fname in ("pgd-512-free", "pgd-512-small"):
        f = WORK / "fit" / f"{fname}.json"
        if f.exists():
            summary[fname] = json.loads(f.read_text())

    out_json = ROOT / "validation" / "results" / "subgrid_validation.json"
    out_json.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Wrote {out_json}", flush=True)

    # 5-panel figure using the nside=2048 painted 512^3 models (Euclid-like z_s = 1.03 & UNIONS-like z_s = 0.64)
    fig, axes = plt.subplots(1, 5, figsize=(20.5, 3.9))
    primary = [n for n, _, np_, _ in MODEL_SPECS if np_ == 2048 and n in plot_data]
    survey_main = "Euclid-like"

    # (a) 512^3 1000 Mpc/h box P(k) / HMcode-2020
    ax = axes[0]
    if emubox is not None:
        k_h = np.asarray(emubox["k_mpc"]) / 0.6711
        for c, col, lab in (("emulator", "C2", "Emulator"), ("pm2", "C0", "PM (2x)"), ("lpt", "0.5", "2LPT")):
            for z, ls in (("z0", "-"), ("z1", ":")):
                ax.plot(k_h, np.asarray(emubox[z][c]) / np.asarray(emubox[z]["mead2020"]),
                        color=col, ls=ls, label=lab if z == "z0" else None)
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.axhspan(0.95, 1.05, color="0.92", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(0.03, 1.6)
        ax.set_ylim(0.4, 1.2)
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.set_ylabel(r"$P(k)$ / HMcode-2020")
        ax.set_title(r"(a) $512^3$ box, $z=0$ (solid), $1$ (dot)", fontsize=9.5)
        ax.legend(fontsize=7.2, loc="lower left")

    # (b) Shell C_ell (shot-noise subtracted) at z=0.13 and z=0.48
    ax = axes[1]
    ax.axhspan(0.95, 1.05, color="0.92", zorder=0)
    for m in primary:
        d = plot_data[m]
        ax.plot(ell, d["entry"]["shells"]["2"]["cl_ratio_sub"], color=d["col"], label=d["label"])
        ax.plot(ell, d["entry"]["shells"]["9"]["cl_ratio_sub"], color=d["col"], ls=":")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(50, 1800)
    ax.set_ylim(0.55, 1.25)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"shell $C_\ell$ (sub) / ref.")
    ax.set_title("(b) shell $z=0.13$ (solid), $0.48$ (dot)", fontsize=9.5)
    ax.legend(fontsize=7.0, loc="lower left")

    # (c) Convergence C_ell (shot-noise subtracted) for Euclid-like (solid) and UNIONS-like (dashed)
    ax = axes[2]
    ax.axhspan(0.95, 1.05, color="0.92", zorder=0)
    for m in primary:
        d = plot_data[m]
        ax.plot(ell, d["entry"]["surveys"]["Euclid-like"]["cl_ratio_sub"], color=d["col"], lw=1.4)
        ax.plot(ell, d["entry"]["surveys"]["UNIONS-like"]["cl_ratio_sub"], color=d["col"], ls="--", lw=1.0, alpha=0.8)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(80, 1800)
    ax.set_ylim(0.7, 1.2)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$ (shot-sub) / ref.")
    ax.set_title(r"(c) $\kappa$, $z_s=1.03$ (solid), $0.64$ (dash)", fontsize=9.5)

    # (d) Skewness (solid) and excess kurtosis (dashed) at 2', 5', 10'
    ax = axes[3]
    scales_num = np.array([2.0, 5.0, 10.0])
    ax.axhspan(0.95, 1.05, color="0.92", zorder=0)
    for m in primary:
        d = plot_data[m]
        sv = d["entry"]["surveys"][survey_main]
        s3 = [sv["s3_ratio"][k] for k in SCALES]
        k4 = [sv["kurt_ratio"][k] for k in SCALES]
        ax.plot(scales_num, s3, color=d["col"], marker="o", ms=4.5, lw=1.4)
        ax.plot(scales_num, k4, color=d["col"], marker="s", ms=3.5, ls="--", lw=1.0, alpha=0.85)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("smoothing [arcmin]")
    ax.set_ylabel(r"moment / ref. ($S_3$ solid, $K_4$ dash)")
    ax.set_ylim(0.5, 1.25)
    ax.set_title(r"(d) skewness & kurtosis ($z_s=1.03$)", fontsize=9.5)

    # (e) Peak counts (5 arcmin)
    ax = axes[4]
    ax.axhspan(0.95, 1.05, color="0.92", zorder=0)
    for m in primary:
        d = plot_data[m]
        sv = d["entry"]["surveys"][survey_main]
        pk = np.asarray(sv["peaks_5arcmin"])
        pk_ref = np.asarray(sv["peaks_ref_5arcmin"])
        good = (pk_ref > 20) & (nu_c > -1)
        ax.plot(nu_c[good], pk[good] / pk_ref[good], color=d["col"], lw=1.4)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel(r"peak height $\nu$ (5 arcmin)")
    ax.set_ylabel("peak counts / reference")
    ax.set_ylim(0.6, 1.3)
    ax.set_title(r"(e) peaks ($z_s=1.03$)", fontsize=9.5)

    fig.tight_layout()
    out_fig = ROOT / "docs" / "figures" / "nbody_subgrid.png"
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_fig}", flush=True)


if __name__ == "__main__":
    main()
