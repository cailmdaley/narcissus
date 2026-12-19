"""Consolidate scaling benchmark JSONL files and generate plots for docs/scaling.md."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR = ROOT / "docs" / "figures"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def load_all() -> dict:
    # Later files supersede earlier ones for the same configuration.
    order = [
        RESULTS_DIR / "scale_base.jsonl",
        RESULTS_DIR / "scale_8192.jsonl",
        RESULTS_DIR / "scale_8192_stages.jsonl",
        RESULTS_DIR / "scale_8192_grad.jsonl",
    ]
    raw = {}
    overhead = {}
    stages = {}
    grad = {}

    for fn in order:
        if not fn.exists():
            continue
        for line in fn.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status", "ok") != "ok":
                continue
            b = r.get("bench")
            if b == "raw":
                raw[(r["nside"], r["lmax"], r["nthreads"], r["op"])] = r
            elif b == "jaxbind_overhead":
                overhead[(r["nside"], r["lmax"], r["nthreads"])] = r
            elif b == "stages":
                stages[(r["code"], r["nside"], r["lmax"], r["nthreads"])] = r
            elif b == "grad":
                grad[(r["mode"], r["nside"], r["lmax"], r["nshells"], r["nthreads"])] = r

    return {"raw": raw, "overhead": overhead, "stages": stages, "grad": grad}


def make_plot_sht_and_threads(data: dict) -> None:
    raw = data["raw"]
    stages = data["stages"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left panel: Raw SHT times at 64 threads vs nside (lmax = 2*nside)
    nsides = [1024, 2048, 4096, 8192]
    x = np.arange(len(nsides))

    series = [
        ("healpy alm2map (s=0)", "hp_alm2map_s0", "C0", "--", "o"),
        ("ducc0 synthesis (s=0)", "ducc_syn_s0", "C0", "-", "s"),
        ("narcissus/jaxbind alm2map (s=0)", "jax_alm2map_s0", "C0", ":", "^"),
        ("healpy alm2map_spin (s=2)", "hp_alm2map_s2", "C1", "--", "o"),
        ("ducc0 synthesis (s=2)", "ducc_syn_s2", "C1", "-", "s"),
        ("healpy map2alm unif (s=0, iter=3)", "hp_map2alm_s0_unif3", "C5", "--", "o"),
        ("narcissus map2alm unif (s=0, niter=3)", "jax_map2alm_s0_unif3", "C5", "-", "^"),
    ]
    for label, op, color, ls, marker in series:
        ys = [raw[(ns, 2 * ns, 64, op)]["mean_s"] for ns in nsides]
        ax1.plot(nsides, ys, label=label, color=color, ls=ls, marker=marker, ms=6)

    # Also plot healpy pixwin iter=0 (GLASS default) for nside <= 4096
    ns_pix = [1024, 2048, 4096]
    ys_pix = [raw[(ns, 2 * ns, 64, "hp_map2alm_s0_pix3")]["mean_s"] for ns in ns_pix]
    ax1.plot(ns_pix, ys_pix, label="healpy map2alm pix-wt (s=0, iter=0)", color="C4", ls="-.", marker="D", ms=6)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(nsides)
    ax1.set_xticklabels([str(n) for n in nsides])
    ax1.set_xlabel("HEALPix $N_{\\mathrm{side}}$ ($\\ell_{\\max} = 2 N_{\\mathrm{side}}$)")
    ax1.set_ylabel("Wall time per transform [s] (64 threads, Rome)")
    ax1.set_title("Isolated transforms")
    ax1.legend(loc="upper left")

    # Right panel: Thread scaling of 5-shell realization (GLASS vs narcissus)
    threads = [8, 32, 64]
    colors = {1024: "C0", 2048: "C3", 4096: "C5", 8192: "C1"}
    for ns in nsides:
        lmax = 2 * ns
        g_t = [stages[("glass", ns, lmax, nt)]["e2e_s"] for nt in threads]
        f_t = [stages[("narcissus", ns, lmax, nt)]["e2e_s"] for nt in threads]
        ax2.plot(threads, g_t, color=colors[ns], ls="--", marker="o", ms=6,
                 label=f"GLASS $N_{{side}}={ns}$")
        ax2.plot(threads, f_t, color=colors[ns], ls="-", marker="s", ms=6,
                 label=f"narcissus $N_{{side}}={ns}$")
        # Annotate 64-thread speedup to the right of x=64
        sp = g_t[-1] / f_t[-1]
        ax2.annotate(f"{sp:.2f}×", xy=(64, f_t[-1]), xytext=(68, f_t[-1]),
                     va="center", color=colors[ns])

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(threads)
    ax2.set_xticklabels([str(t) for t in threads])
    ax2.set_xlim(7, 92)
    ax2.set_xlabel("Threads (AMD EPYC 7532 Rome)")
    ax2.set_ylabel("5-shell realization wall time [s]")
    ax2.set_title("Thread scaling of one realisation (5 shells)")
    ax2.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_sht_and_threads.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_plot_stage_breakdown(data: dict) -> None:
    stages = data["stages"]
    configs = [
        (1024, 2048, "1024\n($\\ell_{\\max}=2048$)"),
        (2048, 4096, "2048\n($\\ell_{\\max}=4096$)"),
        (4096, 8192, "4096\n($\\ell_{\\max}=8192$)"),
        (8192, 8192, "8192\n($\\ell_{\\max}=8192$)"),
        (8192, 16384, "8192\n($\\ell_{\\max}=16384$)"),
    ]
    stage_keys = [
        ("alm_gen_corr_s", "alm gen + corr (non-SHT)", "C0"),
        ("lognormal_s", "lognormal expm1 (non-SHT)", "C1"),
        ("born_s", "Born recurrence (non-SHT)", "C5"),
        ("synthesis_s", "5× spin-0 synthesis (SHT)", "C3"),
        ("kappa_to_shear_s", "$\\kappa \\to \\gamma$ (SHT)", "C2"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    x = np.arange(len(configs))
    w = 0.36

    # Left: Fractional stacked bars at 64 threads
    for idx_c, code in enumerate(["glass", "narcissus"]):
        offset = -w / 2 if code == "glass" else w / 2
        bottom = np.zeros(len(configs))
        totals = np.array([
            sum(stages[(code, ns, lmax, 64)][k] for k, _, _ in stage_keys)
            for ns, lmax, _ in configs
        ])
        for k, label, color in stage_keys:
            vals = np.array([stages[(code, ns, lmax, 64)][k] for ns, lmax, _ in configs]) / totals * 100.0
            ax1.bar(
                x + offset, vals, w, bottom=bottom, color=color,
                edgecolor="white" if code == "glass" else "black",
                linewidth=0.6 if code == "glass" else 0.9,
                hatch="//" if code == "glass" else "",
                label=label if idx_c == 1 else None,
            )
            bottom += vals
        # Label G / N above bars
        for xi in x:
            ax1.text(xi + offset, 101.5, "G" if code == "glass" else "N",
                     ha="center", va="bottom")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[2] for c in configs])
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Share of realization time [%] (64 threads)")
    ax1.set_title("Share of time per stage: G = GLASS (hatched), N = narcissus", pad=44)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3)

    # Right: Side-by-side (non-stacked) SHT vs non-SHT wall times at 64 threads on log scale
    g_sht, g_non, f_sht, f_non = [], [], [], []
    for ns, lmax, _ in configs:
        rg = stages[("glass", ns, lmax, 64)]
        rf = stages[("narcissus", ns, lmax, 64)]
        g_sht.append(rg["synthesis_s"] + rg["kappa_to_shear_s"])
        g_non.append(rg["alm_gen_corr_s"] + rg["lognormal_s"] + rg["born_s"])
        # Split narcissus e2e time by stage ratio (JIT fuses lognormal + born)
        f_sum = rf["synthesis_s"] + rf["kappa_to_shear_s"] + rf["alm_gen_corr_s"] + rf["lognormal_s"] + rf["born_s"]
        f_sht_frac = (rf["synthesis_s"] + rf["kappa_to_shear_s"]) / f_sum
        f_sht.append(rf["e2e_s"] * f_sht_frac)
        f_non.append(rf["e2e_s"] * (1.0 - f_sht_frac))

    bw = 0.18
    ax2.bar(x - 1.5 * bw, g_sht, bw, color="C2", hatch="//", edgecolor="white", label="GLASS SHT (healpy)")
    ax2.bar(x - 0.5 * bw, g_non, bw, color="C1", hatch="//", edgecolor="white", label="GLASS non-SHT (NumPy)")
    ax2.bar(x + 0.5 * bw, f_sht, bw, color="C2", edgecolor="black", lw=0.7, label="narcissus SHT (ducc0)")
    ax2.bar(x + 1.5 * bw, f_non, bw, color="C1", edgecolor="black", lw=0.7, label="narcissus non-SHT (XLA)")

    for i, (ns, lmax, _) in enumerate(configs):
        tg = stages[("glass", ns, lmax, 64)]["e2e_s"]
        tf = stages[("narcissus", ns, lmax, 64)]["e2e_s"]
        top_y = max(g_sht[i], g_non[i], f_sht[i], f_non[i])
        ax2.text(x[i], top_y * 1.18, f"{tg / tf:.1f}×", ha="center", va="bottom")

    ax2.set_yscale("log")
    ymin = min(f_non) * 0.5
    ymax = max(max(g_sht), max(g_non)) * 6.0
    ax2.set_ylim(ymin, ymax)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[2] for c in configs])
    ax2.set_ylabel("Wall time per stage group [s] (64 threads)")
    ax2.set_title("SHT against non-SHT time (labels: total speedup)")
    ax2.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_stage_breakdown.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_plot_grad_memory(data: dict) -> None:
    grad = data["grad"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Reverse-mode peak RSS vs shell count S for current code (all measured points)
    curves = [
        ("ckpt_stream_f64", 2048, 4096, "streamed f64, $N_{\\mathrm{side}}=2048$", "C2", "-", "o"),
        ("ckpt_stream_f64", 4096, 8192, "streamed f64, $N_{\\mathrm{side}}=4096$", "C0", "-", "s"),
        ("ckpt_stream_f32", 4096, 8192, "streamed f32, $N_{\\mathrm{side}}=4096$", "C5", "-", "^"),
        ("standard_f64", 4096, 8192, "all shells held f64, $N_{\\mathrm{side}}=4096$", "C1", "--", "o"),
        ("ckpt_stream_f64", 8192, 16384, "streamed f64, $N_{\\mathrm{side}}=8192$", "C4", "-", "s"),
        ("ckpt_stream_f32", 8192, 16384, "streamed f32, $N_{\\mathrm{side}}=8192$", "C3", "-", "^"),
        ("standard_f64", 8192, 16384, "all shells held f64, $N_{\\mathrm{side}}=8192$", "C1", ":", "D"),
    ]
    ymax_rss = 100.0
    for mode, ns, lmax, label, color, ls, marker in curves:
        pts = sorted(
            (s, grad[(mode, ns, lmax, s, 64)]["rss_vg_mb"] / 1024.0)
            for s in (5, 20, 50)
            if (mode, ns, lmax, s, 64) in grad
        )
        if not pts:
            continue
        ss, ms = zip(*pts)
        ymax_rss = max(ymax_rss, max(ms))
        ax1.plot(ss, ms, linestyle=ls, marker=marker, color=color, ms=6.5, label=label)

    ax1.axhline(249, color="gray", ls="--", lw=0.9)
    ax1.text(24, 234, "Narval std node (249 GiB)", ha="left", va="top", color="gray")
    ax1.axhline(2000, color="0.2", ls=":", lw=0.9)
    ax1.text(3.5, 2120, "Narval cpularge (2 TiB)", ha="left", va="bottom", color="0.2")

    ax1.set_yscale("log")
    ax1.set_xticks([5, 20, 50])
    ax1.set_xlim(2, 54)
    ax1.set_ylim(5, max(3200, ymax_rss * 2.2))
    ax1.set_xlabel("Number of shells $S$ ($n_{\\mathrm{corr}}=3$, 64 threads)")
    ax1.set_ylabel("Reverse-mode (value_and_grad) peak RSS [GiB]")
    ax1.set_title("Reverse-mode peak memory")
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))

    # Right: Forward vs value_and_grad wall time across nside (S=5, 64 threads)
    nsides = [1024, 2048, 4096, 8192]
    t_fwd = [grad[("ckpt_stream_f64", ns, 2 * ns, 5, 64)]["t_fwd_s"] for ns in nsides]
    t_vg_ck64 = [grad[("ckpt_stream_f64", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]
    t_vg_ck32 = [grad[("ckpt_stream_f32", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]
    t_vg_std = [grad[("standard_f64", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]

    ax2.plot(nsides, t_fwd, "o-", color="C0", ms=6.5, label="Forward (streamed f64)")
    ax2.plot(nsides, t_vg_ck64, "s-", color="C4", ms=6.5, label="value_and_grad (streamed f64)")
    ax2.plot(nsides, t_vg_ck32, "^-", color="C5", ms=6.5, label="value_and_grad (streamed f32)")
    ax2.plot(nsides, t_vg_std, "D--", color="C1", ms=6.0, label="value_and_grad (all shells held f64)")

    for ns, tf, tv in zip(nsides, t_fwd, t_vg_ck64):
        if ns == 1024:
            xytext, ha = (0, 10), "left"
        else:
            xytext, ha = (-4, 7), "right"
        ax2.annotate(f"{tv / tf:.2f}×", xy=(ns, tv), xytext=xytext,
                     textcoords="offset points", ha=ha, color="C4")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(nsides)
    ax2.set_xticklabels([str(n) for n in nsides])
    ax2.set_xlabel("HEALPix $N_{\\mathrm{side}}$ ($\\ell_{\\max} = 2 N_{\\mathrm{side}}$, $S=5$ shells)")
    ax2.set_ylabel("Wall time [s] (64 threads, Rome)")
    ax2.set_title("Forward and reverse-mode time ($S=5$)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_grad_memory.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    data = load_all()
    make_plot_sht_and_threads(data)
    make_plot_stage_breakdown(data)
    make_plot_grad_memory(data)

    # Save consolidated JSON
    out_json = RESULTS_DIR / "scaling_summary.json"
    serial = {
        "raw": list(data["raw"].values()),
        "jaxbind_overhead": list(data["overhead"].values()),
        "stages": list(data["stages"].values()),
        "grad": list(data["grad"].values()),
    }
    out_json.write_text(json.dumps(serial, indent=2))
    print(f"Wrote {out_json} ({sum(len(v) for v in serial.values())} records)")


if __name__ == "__main__":
    main()
