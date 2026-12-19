"""Figures and summary numbers for the `nbody` validation against Takahashi et al. (2017).

Reads the per-model statistics written by `validation/validate_nbody.py compare` and writes
`validation/results/nbody_validation.json` and the figures `docs/figures/nbody_*.png`.

Survey errors: a statistic's error for a survey of area `A` is its scatter between the
12 HEALPix base pixels of the reference sky (3438 deg^2 each, about the UNIONS area),
scaled by `sqrt(3438 deg^2 / A)`; angular power spectra use the Gaussian error with
shape noise. A model is "accurate enough" for a survey where its deviation from the
reference stays below that error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ["NBODY_WORK"]) / "compare"
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

PATCH_DEG2 = 41252.96 / 12
SURVEYS = {
    "UNIONS-like": dict(area_deg2=3500.0, n_gal=7.0, sigma_e=0.30, zs=0.643),
    "Euclid-like": dict(area_deg2=14000.0, n_gal=30.0, sigma_e=0.26, zs=1.033),
}
SHELL_Z = {"2": 0.129, "5": 0.294, "9": 0.476, "15": 0.907}
LABELS = {
    "lognormal": "lognormal (reference $C_\\ell$)",
    "lognormal-shift": "lognormal, shifts fit to N-body skewness",
    "lognormal-shift-pt": "lognormal, shifts from perturbation theory",
    "lpt-n512-L1000": "2LPT",
    "pm-n512-L1000-sps20": "PM, 3 steps",
    "pm-n512-L1000-sps5": "PM, 8 steps",
    "pm-n512-L1000-sps2": "PM, 14 steps",
    "pm-n512-L1000": "PM, 24 steps",
    "pm-n256-L1000": "PM, 24 steps, $256^3$",
    "pm-n512-L500": "PM, 24 steps, 500 $h^{-1}$Mpc box",
    "pm-n512-L1000-m1": "PM, 24 steps, mesh $1\\times$",
    "jaxfli-n512-L2000": "jax-fli PM, 2000 $h^{-1}$Mpc box",
    "pm-n512-L2000": "PM, 24 steps, 2000 $h^{-1}$Mpc box",
    "pm-n256-L2000": "PM, $256^3$, 2000 $h^{-1}$Mpc box",
    "pm-n256-L2000-m1": "PM, $256^3$, 2000 $h^{-1}$Mpc box, mesh $1\\times$",
    "jaxfli-n256-L2000": "jax-fli PM, $256^3$, 2000 $h^{-1}$Mpc box",
    "pm-n512-L2000-ns1024": "PM, $512^3$, 2000 $h^{-1}$Mpc box",
    "jaxfli-n512-L2000-ns1024": "jax-fli PM, $512^3$, 2000 $h^{-1}$Mpc box",
}
MAIN = ["lognormal", "lpt-n512-L1000", "pm-n512-L1000-sps20", "pm-n512-L1000-sps5", "pm-n512-L1000"]
RESOLUTION = ["pm-n512-L500", "pm-n512-L1000", "pm-n512-L1000-m1", "pm-n256-L1000", "pm-n256-L2000-m1", "jaxfli-n256-L2000"]


def load(name: str) -> dict | None:
    f = WORK / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def kappa_stat(records: list, survey: str, key: str, stat: str, part: str = "all") -> np.ndarray:
    """Mean over realisations of one statistic of the smoothed convergence."""
    return np.mean([np.asarray(r["kappa"][survey][key][part][stat], dtype=float) for r in records], axis=0)


def survey_error(truth_rec: dict, survey: str, key: str, stat: str) -> np.ndarray:
    """Fractional error of a full-sky statistic for a survey, from the 12-patch scatter."""
    patches = np.array([np.asarray(truth_rec["kappa"][survey][key][f"p{i}"][stat], dtype=float) for i in range(12)])
    mean = patches.mean(axis=0)
    frac = patches.std(axis=0, ddof=1) / np.where(mean != 0, np.abs(mean), np.inf)
    return frac * np.sqrt(PATCH_DEG2 / SURVEYS[survey]["area_deg2"])


def cl_error(ell: np.ndarray, edges: np.ndarray, cl: np.ndarray, survey: str) -> np.ndarray:
    """Fractional Gaussian error of binned convergence power with shape noise."""
    s = SURVEYS[survey]
    n_sr = s["n_gal"] * (180.0 * 60.0 / np.pi) ** 2
    noise = s["sigma_e"] ** 2 / n_sr
    fsky = s["area_deg2"] / 41252.96
    width = np.diff(edges)
    return np.sqrt(2.0 / ((2 * ell + 1) * width * fsky)) * (1.0 + noise / cl)


def main() -> None:
    truth = load("truth")
    ray = load("raytrace")
    edges = np.asarray(truth["ell_edges"])
    ell = np.sqrt(edges[:-1] * edges[1:])
    nu = np.asarray(truth["peak_nu"])
    nu_c = 0.5 * (nu[1:] + nu[:-1])
    pdf_nu = np.asarray(truth["pdf_nu"])
    pdf_c = 0.5 * (pdf_nu[1:] + pdf_nu[:-1])
    t = truth["records"][0]
    painted = load("truth-painted")
    tp = painted["records"][0] if painted is not None else t
    models = {m: load(m) for m in LABELS}
    models = {m: d for m, d in models.items() if d is not None}

    summary = {"surveys": SURVEYS, "ell": ell.tolist(), "peak_nu": nu_c.tolist(), "models": {}}
    if ray is not None:
        born = {}
        for survey in SURVEYS:
            born[survey] = {
                "cl_ratio_born_over_raytrace": (
                    np.asarray(t["kappa"][survey]["cl"]) / np.mean([r["kappa"][survey]["cl"] for r in ray["records"]], axis=0)
                ).tolist(),
                "s3_born_r000": {k: t["kappa"][survey][k]["all"]["s3"] for k in ("2arcmin", "5arcmin", "10arcmin")},
                "s3_raytrace_r000": {k: ray["records"][0]["kappa"][survey][k]["all"]["s3"] for k in ("2arcmin", "5arcmin", "10arcmin")},
                "s3_raytrace_mean": {
                    k: float(np.mean([r["kappa"][survey][k]["all"]["s3"] for r in ray["records"]])) for k in ("2arcmin", "5arcmin", "10arcmin")
                },
                "s3_raytrace_std": {
                    k: float(np.std([r["kappa"][survey][k]["all"]["s3"] for r in ray["records"]], ddof=1)) for k in ("2arcmin", "5arcmin", "10arcmin")
                },
            }
        summary["born_vs_raytrace"] = born

    for name, d in models.items():
        recs = d["records"]
        # Particle maps carry the painting kernel; compare them with the reference seen through it.
        ref = t if name.startswith("lognormal") else tp
        entry = {"label": LABELS[name], "n_realisations": len(recs), "timing": d.get("timing"), "shells": {}, "kappa": {}}
        for s, z in SHELL_Z.items():
            ratio = np.mean([r["shell_cl"][s] for r in recs], axis=0) / np.asarray(ref["shell_cl"][s])
            entry["shells"][s] = dict(
                z=z,
                cl_ratio=ratio.tolist(),
                s3_pixel=float(np.mean([r["shell_s3"][s][0] for r in recs])),
                s3_10arcmin=float(np.mean([r["shell_s3"][s][1] for r in recs])),
                s3_pixel_truth=t["shell_s3"][s][0],
                s3_10arcmin_truth=t["shell_s3"][s][1],
            )
        for survey in SURVEYS:
            # Convergence power: the mean of the 10 ray-traced reference realisations, which
            # agrees with Born on the shells to 1% above ell = 100, seen through the painting
            # kernel for particle models.
            cl_t = np.asarray(ref["kappa"][survey]["cl"])
            if ray is not None:
                cl_t = cl_t / np.asarray(t["kappa"][survey]["cl"]) * np.mean([r["kappa"][survey]["cl"] for r in ray["records"]], axis=0)
            cl_m = np.mean([r["kappa"][survey]["cl"] for r in recs], axis=0)
            err = cl_error(ell, edges, cl_t, survey)
            dev = (cl_m / cl_t - 1.0) / err
            # Below ell = 100 the realisations' cosmic variance dominates.
            bad = np.flatnonzero((np.abs(dev) > 1.0) & (ell >= 100))
            sk = {}
            for key in ("2arcmin", "5arcmin", "10arcmin", "2arcmin+noise", "5arcmin+noise", "10arcmin+noise"):
                s3_m, s3_t = kappa_stat(recs, survey, key, "s3"), ref["kappa"][survey][key]["all"]["s3"]
                pk_m, pk_t = kappa_stat(recs, survey, key, "peaks"), np.asarray(ref["kappa"][survey][key]["all"]["peaks"], float)
                mn_m, mn_t = kappa_stat(recs, survey, key, "minima"), np.asarray(ref["kappa"][survey][key]["all"]["minima"], float)
                pk_err, mn_err = survey_error(t, survey, key, "peaks"), survey_error(t, survey, key, "minima")
                s3_err = survey_error(t, survey, key, "s3")
                use_pk = pk_t > 100
                use_mn = mn_t > 100
                sk[key] = dict(
                    s3=float(s3_m),
                    s3_truth=float(s3_t),
                    s3_dev_sigma=float((s3_m - s3_t) / (abs(s3_t) * s3_err)),
                    peaks_ratio=(pk_m / np.maximum(pk_t, 1)).tolist(),
                    s3_err_frac=float(s3_err),
                    peaks_dev_sigma_max=float(np.max(np.abs((pk_m / pk_t - 1)[use_pk] / pk_err[use_pk]))),
                    minima_ratio=(mn_m / np.maximum(mn_t, 1)).tolist(),
                    minima_dev_sigma_max=float(np.max(np.abs((mn_m / mn_t - 1)[use_mn] / mn_err[use_mn]))),
                    pdf_ratio=(kappa_stat(recs, survey, key, "pdf") / np.maximum(np.asarray(ref["kappa"][survey][key]["all"]["pdf"], float), 1)).tolist(),
                    var_ratio=float(kappa_stat(recs, survey, key, "var") / ref["kappa"][survey][key]["all"]["var"]),
                )
            entry["kappa"][survey] = dict(
                cl_ratio=(cl_m / cl_t).tolist(),
                cl_dev_sigma=dev.tolist(),
                ell_max_within_error=float(edges[bad[0]]) if bad.size else float(edges[-1]),
                maps=sk,
            )
        summary["models"][name] = entry

    if painted is not None:
        summary["painting_kernel_cl_ratio"] = {
            survey: (np.asarray(tp["kappa"][survey]["cl"]) / np.asarray(t["kappa"][survey]["cl"])).tolist() for survey in SURVEYS
        }
    out = ROOT / "validation" / "results" / "nbody_validation.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")
    figure_main(summary, t, models, ell, edges, nu_c, pdf_c)
    figure_resolution(summary, t, models, ell, edges, nu_c)
    figure_shifts(summary, t, models, nu_c, pdf_c)


def figure_shifts(summary, t, models, nu_c, pdf_c) -> None:
    """Lognormal shells with tuned shifts against PM and the N-body reference."""
    shown = [m for m in ("lognormal", "lognormal-shift-pt", "lognormal-shift", "pm-n512-L1000") if m in models]
    survey = "Euclid-like"
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.6))
    ax = axes[0]
    scales = np.array([2.0, 5.0, 10.0])
    for i, m in enumerate(shown):
        maps = summary["models"][m]["kappa"][survey]["maps"]
        ax.plot(scales, [maps[f"{s:g}arcmin"]["s3"] / maps[f"{s:g}arcmin"]["s3_truth"] for s in scales], marker="o", color=f"C{i}", label=LABELS[m])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("Gaussian smoothing FWHM [arcmin]")
    ax.set_ylabel("skewness / reference")
    ax.set_title("(a) convergence skewness, noise-free")
    ax.set_ylim(0.4, 1.05)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    for ax, stat, key, title in ((axes[1], "pdf", "5arcmin", "(b) one-point PDF, 5 arcmin"),
                                 (axes[2], "peaks", "5arcmin+noise", "(c) peaks, 5 arcmin, noise"),
                                 (axes[3], "minima", "5arcmin+noise", "(d) minima, 5 arcmin, noise")):
        x = pdf_c if stat == "pdf" else nu_c
        ref = np.asarray(t["kappa"][survey][key]["all"][stat], float)
        use = ref > 100
        if stat != "pdf":
            e = survey_error(t, survey, key, stat)
            ax.fill_between(x[use], (1 - e)[use], (1 + e)[use], color="0.88", label="Euclid-like error")
            ax.legend(loc="upper left", fontsize=7)
        for i, m in enumerate(shown):
            ratio = np.asarray(summary["models"][m]["kappa"][survey]["maps"][key][f"{stat}_ratio"])
            ax.plot(x[use], ratio[use], color=f"C{i}")
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_ylim(0.0, 2.0)
        ax.set_xlabel(r"$\nu = \kappa / \sigma_\kappa$")
        ax.set_ylabel(f"{'PDF' if stat == 'pdf' else stat} / reference")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "nbody_lognormal_shifts.png")
    print("wrote docs/figures/nbody_lognormal_shifts.png")


def figure_resolution(summary, t, models, ell, edges, nu_c) -> None:
    """Convergence statistics against particle spacing, box size and code."""
    shown = [m for m in RESOLUTION if m in models]
    survey = "Euclid-like"
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    ax = axes[0]
    err = cl_error(ell, edges, np.asarray(t["kappa"][survey]["cl"]), survey)
    ax.fill_between(ell, 1 - err, 1 + err, color="0.88", label="Euclid-like error")
    for i, m in enumerate(shown):
        ls = "--" if m.startswith("jaxfli") else "-"
        ax.semilogx(ell, summary["models"][m]["kappa"][survey]["cl_ratio"], ls=ls, color=f"C{i % 6}", label=LABELS[m])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_ylim(0.5, 1.3)
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$ / reference")
    ax.set_title(r"(a) convergence power, $z_s = 1.03$")
    ax.legend(loc="lower left", fontsize=7)
    ax = axes[1]
    scales = np.array([2.0, 5.0, 10.0])
    for i, m in enumerate(shown):
        ls = "--" if m.startswith("jaxfli") else "-"
        maps = summary["models"][m]["kappa"][survey]["maps"]
        ax.plot(scales, [maps[f"{s:g}arcmin"]["s3"] / maps[f"{s:g}arcmin"]["s3_truth"] for s in scales], ls=ls, marker=".", color=f"C{i % 6}")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("Gaussian smoothing FWHM [arcmin]")
    ax.set_ylabel("convergence skewness / reference")
    ax.set_title("(b) skewness, noise-free")
    ax = axes[2]
    key = "5arcmin+noise"
    ref = np.asarray(t["kappa"][survey][key]["all"]["peaks"], float)
    use = ref > 100
    e = survey_error(t, survey, key, "peaks")
    ax.fill_between(nu_c[use], (1 - e)[use], (1 + e)[use], color="0.88")
    for i, m in enumerate(shown):
        ls = "--" if m.startswith("jaxfli") else "-"
        ax.plot(nu_c[use], np.asarray(summary["models"][m]["kappa"][survey]["maps"][key]["peaks_ratio"])[use], ls=ls, color=f"C{i % 6}")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_ylim(0.0, 2.0)
    ax.set_xlabel(r"$\nu = \kappa / \sigma_\kappa$")
    ax.set_ylabel("peaks / reference")
    ax.set_title("(c) peak counts, 5 arcmin, with shape noise")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "nbody_resolution.png")
    print("wrote docs/figures/nbody_resolution.png")


def figure_main(summary, t, models, ell, edges, nu_c, pdf_c) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    survey = "Euclid-like"
    shown = [m for m in MAIN if m in models]

    ax = axes[0, 0]
    for m in shown:
        ax.semilogx(ell, summary["models"][m]["shells"]["9"]["cl_ratio"], label=LABELS[m])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_ylim(0.5, 1.3)
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\delta\delta}$ / reference")
    ax.set_title(r"(a) matter shell at $z = 0.48$")
    ax.legend(loc="lower left")

    ax = axes[0, 1]
    cl_t = np.asarray(t["kappa"][survey]["cl"])
    err = cl_error(ell, edges, cl_t, survey)
    ax.fill_between(ell, 1 - err, 1 + err, color="0.88", label="Euclid-like error")
    for m in shown:
        ax.semilogx(ell, summary["models"][m]["kappa"][survey]["cl_ratio"])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_ylim(0.7, 1.2)
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$ / reference")
    ax.set_title(r"(b) convergence, $z_s = 1.03$")
    ax.legend(loc="lower left")

    ax = axes[0, 2]
    scales = np.array([2.0, 5.0, 10.0])
    s3_err = np.array([survey_error(t, survey, f"{th:g}arcmin+noise", "s3") for th in scales])
    ax.fill_between(scales, 1 - s3_err, 1 + s3_err, color="0.88", label="Euclid-like error, with noise")
    for m in shown:
        maps = summary["models"][m]["kappa"][survey]["maps"]
        ax.plot(scales, [maps[f"{s:g}arcmin"]["s3"] / maps[f"{s:g}arcmin"]["s3_truth"] for s in scales], marker=".")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_ylim(0.3, 1.2)
    ax.set_xlabel("Gaussian smoothing FWHM [arcmin]")
    ax.set_ylabel("skewness / reference")
    ax.set_title("(c) convergence skewness, noise-free")
    ax.legend(loc="lower right")

    for ax, stat, title in ((axes[1, 0], "pdf", "(d) one-point PDF, 5 arcmin, noise-free"),
                            (axes[1, 1], "peaks", "(e) peak counts, 5 arcmin, with shape noise"),
                            (axes[1, 2], "minima", "(f) minimum counts, 5 arcmin, with shape noise")):
        key = "5arcmin" if stat == "pdf" else "5arcmin+noise"
        x = pdf_c if stat == "pdf" else nu_c
        ref = np.asarray(t["kappa"][survey][key]["all"][stat], float)
        use = ref > 100
        if stat != "pdf":
            e = survey_error(t, survey, key, stat)
            ax.fill_between(x[use], (1 - e)[use], (1 + e)[use], color="0.88", label="Euclid-like error")
        for m in shown:
            ratio = np.asarray(summary["models"][m]["kappa"][survey]["maps"][key][f"{stat}_ratio"])
            ax.plot(x[use], ratio[use], label=LABELS[m] if stat == "pdf" else None)
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_ylim(0.0, 2.0)
        ax.set_xlabel(r"$\nu = \kappa / \sigma_\kappa$")
        ax.set_ylabel(f"{'PDF' if stat == 'pdf' else stat} / reference")
        ax.set_title(title)
        if stat != "pdf":
            ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "nbody_validation.png")
    print("wrote docs/figures/nbody_validation.png")



def figure_landscape() -> None:
    """Box wall time and gradient memory per code, and lightcone accuracy against cost."""
    rows = json.loads((ROOT / "validation" / "results" / "landscape" / "beyond-lognormal.json").read_text())
    val = json.loads((ROOT / "validation" / "results" / "nbody_validation.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    codes = ["narcissus", "pmwd", "discodj", "jaxpm"]
    names = {"narcissus": "narcissus", "pmwd": "pmwd", "discodj": "DISCO-DJ (BullFrog)", "jaxpm": "JaxPM"}

    def box(code, metric, mesh):
        pts = []
        for r in rows:
            if (r["stage"] == "box" and r["code"] == code and r["metric"].startswith(metric) and "first call" not in r["metric"]
                    and f"mesh {mesh}x" in r["problem"] and "10 PM steps" in r["problem"]):
                pts.append((int(r["problem"].split("^3")[0].split()[-1]), r["value"]))
        return sorted(pts)

    for ax, metric, label, title, yticks in (
        (axes[0], "wall time, forward, steady", "wall time [s]", "(a) box forward, 10 steps, mesh $1\\times$", [0.1, 0.2, 0.5, 1, 2, 5]),
        (axes[1], "wall time, gradient", "wall time [s]", "(b) box gradient, 10 steps, mesh $1\\times$", [0.5, 1, 2, 4]),
    ):
        for i, code in enumerate(codes):
            pts = box(code, metric, 1)
            if pts:
                ax.loglog(*zip(*pts), marker="o", color=f"C{i}", label=names[code])
        ax.set_xlabel("particles per side")
        ax.set_ylabel(label)
        ax.set_title(title)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([256, 320, 384, 448, 512])
        ax.set_xticklabels(["256", "320", "384", "448", "512"])
    axes[0].legend(loc="upper left")
    # Peak-memory labels, placed in empty space; DISCO-DJ and pmwd nearly coincide at 384^3,
    # so DISCO-DJ's labels go to the left and pmwd's there goes further left, in the empty corner.
    memory_offset = {"narcissus": (5, -12), "pmwd": (6, -4), "discodj": (-6, 4), "jaxpm": (6, -4)}
    for i, code in enumerate(codes):
        times = dict(box(code, "wall time, gradient", 1))
        for n, v in box(code, "peak device memory, gradient", 1):
            offset = (-50, 4) if (code, n) == ("pmwd", 384) else memory_offset[code]
            axes[1].annotate(f"{v:.0f} GiB", (n, times[n]), fontsize=7, color=f"C{i}", textcoords="offset points",
                             xytext=offset, ha="right" if code == "discodj" or (code, n) == ("pmwd", 384) else "left")
    axes[1].set_xlim(228, 530)

    ax = axes[2]
    generate = [r["value"] for r in rows if r["code"] == "narcissus" and r["metric"] == "wall time, generate"]
    timing = {"lognormal": float(np.mean(generate))} if generate else {}
    for r in rows:
        if r["stage"] == "lightcone" and r["metric"] == "wall time, forward, steady state" and "--name" in r["command"]:
            name = r["command"].split("--name ")[1].split()[0]
            # The "-timing" reruns time the current code; prefer them.
            if name.endswith("-timing") or name not in timing:
                timing[name.removesuffix("-timing")] = r["value"]
    if "lognormal" in timing:
        timing["lognormal-shift"] = timing["lognormal"]
    pick = {"lognormal": "lognormal", "lognormal-shift": "lognormal, fitted shifts", "lpt-n512-L1000": "2LPT", "pm-n512-L1000-sps20": "PM 3 steps",
            "pm-n512-L1000-sps5": "PM 8 steps", "pm-n512-L1000-sps2": "PM 14 steps", "pm-n512-L1000": "PM 24 steps",
            "pm-n512-L500": "PM 24 steps, $500\\,h^{-1}$Mpc", "jaxfli-n256-L2000": "jax-fli $256^3$, $2000\\,h^{-1}$Mpc",
            "pm-n256-L2000-m1": "PM $256^3$, $2000\\,h^{-1}$Mpc"}
    for i, (name, label) in enumerate(pick.items()):
        if name not in val["models"] or name not in timing:
            continue
        s3 = val["models"][name]["kappa"]["Euclid-like"]["maps"]["5arcmin"]
        ax.scatter(timing[name], s3["s3"] / s3["s3_truth"], color=f"C{i % 6}", marker="s" if "jax-fli" in label else "o")
        offset = {"PM 14 steps": (-48, 6), "2LPT": (4, -10), "lognormal": (4, 4), "PM 3 steps": (-46, 6)}.get(label, (4, 3))
        ha, va = "left", "baseline"
        if label.startswith("PM 24 steps, $500"):
            label, offset, ha, va = label.replace(", ", ",\n"), (-10, -6), "left", "top"
        ax.annotate(label, (timing[name], s3["s3"] / s3["s3_truth"]), fontsize=7, textcoords="offset points",
                    xytext=offset, ha=ha, va=va)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(right=500)
    ax.set_xlabel("wall time per lightcone [s] (A100; lognormal: 8 CPU cores)")
    ax.set_ylabel("convergence skewness / N-body")
    ax.set_title("(c) 20 shells to $z = 1.42$, 5 arcmin, $z_s = 1.03$")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "landscape_beyond_lognormal.png")
    print("wrote docs/figures/landscape_beyond_lognormal.png")



def figure_lowell() -> None:
    """Large-scale shell power against theory, and the reference's uncorrelated box boundaries."""
    low = json.loads((ROOT / "validation" / "results" / "nbody_lowell.json").read_text())
    val = json.loads((ROOT / "validation" / "results" / "nbody_validation.json").read_text())
    edges = np.asarray(low["ell_edges"])
    ell = np.sqrt(edges[:-1] * edges[1:])
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    ax = axes[0]
    names = {"truth": "N-body reference", "pm-n512-L500": "PM, $500\\,h^{-1}$Mpc box", "pm-n512-L1000": "PM, $1000\\,h^{-1}$Mpc box",
             "pm-n512-L2000": "PM, $2000\\,h^{-1}$Mpc box"}
    shells = slice(4, None)
    for i, (name, label) in enumerate(names.items()):
        r = np.asarray(low["models"][name]["ratio_mean"])[shells]
        ax.semilogx(ell, r.mean(axis=0), marker="o", color="k" if name == "truth" else f"C{i}", label=label)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel("shell power / theory")
    ax.set_title("(a) shells at $z = 0.29$ to 1.37, mean")
    ax.legend(loc="lower left", fontsize=7)
    ax = axes[1]
    nb = low["nested_boxes"]
    pair = np.arange(len(nb["adjacent_r_truth"])) + 0.5
    sel = [i for i, e in enumerate(ell) if 60 <= e <= 160]
    ax.plot(pair, np.asarray(nb["adjacent_r_truth"])[:, sel].mean(axis=1), "o-", color="k", label="N-body reference")
    ax.plot(pair, np.asarray(nb["adjacent_r_pm"])[:, sel].mean(axis=1), "o-", color="C2", label="PM, $1000\\,h^{-1}$Mpc box")
    for b in np.flatnonzero(np.diff(nb["box_of_shell"])):
        ax.axvline(b + 0.5, color="0.8", lw=0.8)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xticks(np.arange(0, 20, 3) + 0.5)
    ax.set_xticklabels([str(i) for i in range(0, 20, 3)])
    ax.set_xlabel("shell pair $(i, i+1)$, $i$")
    ax.set_ylabel(r"correlation coefficient, $60 \leq \ell \leq 160$")
    ax.set_title("(b) adjacent shells; grey: reference box edges")
    ax.legend(loc="upper left", fontsize=7)
    ax = axes[2]
    vell = np.asarray(val["ell"])
    for i, survey in enumerate(("UNIONS-like", "Euclid-like")):
        meas = np.asarray(val["models"]["pm-n512-L1000"]["kappa"][survey]["cl_ratio"])
        use = (vell >= 30) & (vell <= 300)
        ax.semilogx(vell[use], meas[use], marker="o", color=f"C{i}", label=f"PM / reference, {survey}")
        ax.semilogx(ell, nb["kappa_power_full_over_same_box_only"][survey], ls="--", color=f"C{i}",
                    label=f"PM with / without cross-box correlation, {survey}")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel("convergence power ratio")
    ax.set_title("(c) convergence power at large scales")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "nbody_lowell.png")
    print("wrote docs/figures/nbody_lowell.png")


if __name__ == "__main__":
    main()
    figure_landscape()
    figure_lowell()
