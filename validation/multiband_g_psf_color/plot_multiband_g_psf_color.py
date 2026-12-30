"""Plot summary figure for multi-band Subaru g chromatic PSF color in blends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="validation/results/multiband_g_psf_color.json")
    ap.add_argument("--out", default="validation/multiband_g_psf_color/multiband_g_psf_color_summary.png")
    args = ap.parse_args()

    with open(args.inp) as f:
        data = json.load(f)

    style_path = Path("docs/assets/narcissus.mplstyle")
    if style_path.exists():
        plt.style.use(str(style_path))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # --- Panel A: Suite 1 synthetic chromatic pair grid (pure fit PSF-color delta) ---
    ax = axes[0]
    seps_all = [0.6, 0.9, 1.2, 1.6, 2.2, 3.0]

    def get_pair_series(bname, tag):
        xs, ys, es = [], [], []
        for s in seps_all:
            if tag == "sym_avg" and s in (0.9, 1.2):
                continue
            rec = data["suite1_grid"][bname][f"sep{s:.1f}_{tag}"]["dm_extra"]["nearest_r_minus_achrom_search"]
            if np.isfinite(rec["dm"]) and np.isfinite(rec["dm_err"]) and rec["dm_err"] < 8.0:
                xs.append(s)
                ys.append(rec["dm"])
                es.append(rec["dm_err"])
        return np.array(xs), np.array(ys), np.array(es)

    for label, bname, tag, col, ls, mk in [
        (r"$r+g$, $\Delta(g\!-\!r)=-1$ (blue tgt)", "rg", "dgr-1.0_dr1.0", "#008c99", "-", "o"),
        (r"$r+g$, $\Delta(g\!-\!r)=+1$ (red tgt)", "rg", "dgr+1.0_dr1.0", "#d2691e", "-", "s"),
        (r"$r+g+z$, $\Delta(g\!-\!r)=-1$", "rgz", "dgr-1.0_dr1.0", "#3f4a9a", "--", "^"),
        (r"$r+g+z$, $\Delta(g\!-\!r)=+1$", "rgz", "dgr+1.0_dr1.0", "#b0850a", "--", "v"),
        (r"$r+g$, sym. $\Delta(g\!-\!r)$ avg", "rg", "sym_avg", "#9a3466", ":", "d"),
    ]:
        x, y, e = get_pair_series(bname, tag)
        ax.errorbar(x, y, yerr=e, color=col, ls=ls, marker=mk, label=label)

    ax.axhline(0.0, color="#5b6470", lw=0.8, ls="--")
    ax.axvspan(0.85, 1.35, color="#e4e1d8", alpha=0.5, label="Unresolved merge (Δr=1)")
    ax.set_xlabel("Pair separation [arcsec]")
    ax.set_ylabel(r"Pure fit $\Delta m$ (nearest-$r$ $-$ true PSF) [$10^{-3}$]")
    ax.set_title("A. Synthetic chromatic pairs (Δr = 1 mag)")
    ax.set_xlim(0.45, 3.15)
    ax.set_ylim(-7.5, 5.5)
    ax.legend(fontsize=7.3, loc="lower right")

    # --- Panel B: Suite 2 real Euclid Q1 EDF-N population ---
    ax = axes[1]
    cnt = data["q1_counts"]

    def pop_weighted_extra(sub_dict, key):
        f_b, f_m, f_i = cnt["f_lt2"], cnt["f_mid"], cnt["f_iso"]
        dm = (
            f_b * sub_dict["blend"]["dm_extra"][key]["dm"]
            + f_m * sub_dict["mid"]["dm_extra"][key]["dm"]
            + f_i * sub_dict["iso"]["dm_extra"][key]["dm"]
        )
        err = np.sqrt(
            (f_b * sub_dict["blend"]["dm_extra"][key]["dm_err"]) ** 2
            + (f_m * sub_dict["mid"]["dm_extra"][key]["dm_err"]) ** 2
            + (f_i * sub_dict["iso"]["dm_extra"][key]["dm_err"]) ** 2
        )
        return dm, err

    slices_b = [
        ("<2″ fainter blue\n(Δ(g−r) < −0.3)", "blend_lt2_fainter_blue"),
        ("<1″ fainter\nthan neighbor", "blend_lt1_fainter"),
        ("All <1″ blends\n(1.8% of sky)", "blend_lt1"),
        ("All <2″ blends\n(9.6% of sky)", "blend"),
        ("<2″ fainter red\n(Δ(g−r) > +0.3)", "blend_lt2_fainter_red"),
        ("Isolated galaxies\n(62.6% of sky)", "iso"),
        ("Full Q1 survey\n(pop. weighted)", "__full__"),
    ]
    y_b = np.arange(len(slices_b))

    cfgs_b = [
        ("rg_084", r"$r+g$ (0.84″, nearest-$r$)", "#008c99", "o", -0.22),
        ("rgz_084", r"$r+g+z$ (0.84″, nearest-$r$)", "#d2691e", "s", 0.0),
        ("rg_065", r"$r+g$ (0.65″, nearest-$r$)", "#2f9450", "^", +0.22),
    ]
    for cfg, lbl, col, mk, dy in cfgs_b:
        sub = data["suite2_q1"][cfg]
        for i, (_, key) in enumerate(slices_b):
            if key == "__full__":
                dm, er = pop_weighted_extra(sub, "nearest_r_minus_achrom_search")
            else:
                r = sub[key]["dm_extra"]["nearest_r_minus_achrom_search"]
                dm, er = r["dm"], r["dm_err"]
            ax.errorbar(dm, i + dy, xerr=er, fmt=mk, color=col, label=lbl if i == 0 else None)

    ax.axvline(0.0, color="#5b6470", lw=0.8, ls="--")
    ax.axvspan(-1.0, 1.0, color="#e4e1d8", alpha=0.35)
    ax.set_yticks(y_b)
    ax.set_yticklabels([s[0] for s in slices_b], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Pure fit $\Delta m$ (nearest-$r$ $-$ true PSF) [$10^{-3}$]")
    ax.set_title("B. Real Euclid Q1 EDF-N environments")
    ax.legend(fontsize=7.3, loc="lower left")

    # --- Panel C: Fixed vs per-shear photometry & noisy fixnoise=True verification ---
    ax = axes[2]
    rows_c = [
        ("Q1 <2″ blends (r+g, 0.84″)\nfixed − per-shear phot",
         data["suite2_q1"]["rg_084"]["blend"]["dm_extra"]["blended_minus_pershear"]),
        ("Q1 <2″ blends (r+g+z, 0.84″)\nfixed − per-shear phot",
         data["suite2_q1"]["rgz_084"]["blend"]["dm_extra"]["blended_minus_pershear"]),
        ("Q1 <2″ blends (r+g, 0.65″)\nfixed − per-shear phot",
         data["suite2_q1"]["rg_065"]["blend"]["dm_extra"]["blended_minus_pershear"]),
        ("Noisy fixnoise <2″ (r+g)\nfixed − per-shear phot",
         data["suite3_noisy"]["rg_noisy"]["all_lt2_cuts"]["dm_extra"]["blended_minus_pershear"]),
        ("Noisy fixnoise <2″ (r+g+z)\nfixed − per-shear phot",
         data["suite3_noisy"]["rgz_noisy"]["all_lt2_cuts"]["dm_extra"]["blended_minus_pershear"]),
        ("Noisy fixnoise <2″ (r+g)\nnearest-r − true PSF",
         data["suite3_noisy"]["rg_noisy"]["all_lt2_cuts"]["dm_extra"]["nearest_r_minus_achrom_search"]),
        ("Noisy fixnoise <2″ (r+g+z)\nnearest-r − true PSF",
         data["suite3_noisy"]["rgz_noisy"]["all_lt2_cuts"]["dm_extra"]["nearest_r_minus_achrom_search"]),
        ("Noisy <2″ fainter blue (r+g)\nnearest-r − true PSF",
         data["suite3_noisy"]["rg_noisy"]["fainter_blue_cuts"]["dm_extra"]["nearest_r_minus_achrom_search"]),
    ]
    y_c = np.arange(len(rows_c))
    for i, (_, rec) in enumerate(rows_c):
        col = "#3f4a9a" if i < 5 else "#008c99"
        mk = "^" if i < 5 else "o"
        ax.errorbar(rec["dm"], i, xerr=rec["dm_err"], fmt=mk, color=col)

    ax.axvline(0.0, color="#5b6470", lw=0.8, ls="--")
    ax.axvspan(-1.0, 1.0, color="#e4e1d8", alpha=0.35)
    ax.set_yticks(y_c)
    ax.set_yticklabels([r[0] for r in rows_c], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired $\Delta m$ [$10^{-3}$]")
    ax.set_title("C. Fixed vs per-shear phot & noisy checks")

    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
