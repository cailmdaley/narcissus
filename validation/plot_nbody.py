"""Figures and summary numbers for the `nbody` validation against Takahashi et al. (2017).

Reads the per-model statistics written by `validation/validate_nbody.py compare` and writes
`validation/results/nbody_validation.json` and the figure `docs/figures/nbody_validation.png`.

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
import matplotlib.ticker
import matplotlib.pyplot as plt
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



if __name__ == "__main__":
    main()
