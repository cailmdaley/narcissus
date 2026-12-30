"""Plot summary figure for Rows 6 & 12 of where-we-depart-from-des-and-rubin."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STYLE = ROOT / "docs/assets/narcissus.mplstyle"
if STYLE.exists():
    plt.style.use(str(STYLE))

RES_DIR = Path(__file__).parent / "results"
r12 = json.loads((RES_DIR / "row12_negflux.json").read_text())
r6 = json.loads((RES_DIR / "row6_shared_stamp.json").read_text())

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=180)

# --- Panel A: Row 12 real-sky negative-flux census (CLAUDS+HSC ELAIS-N1, 1.94M galaxies) ---
ax = axes[0]
c_rgz = r12["census"]["combos"]["r+g+z"]
cats = ["$F_r < 0$\n($r<24.5$)", "$F_r < 0$\n(all)", "$F_g < 0$\n(all)", "$F_z < 0$\n(all)", "Any $F_b < 0$\n(all)"]
v7 = [
    c_rgz["sn7"]["p_neg_r_lt245"] * 100,
    c_rgz["sn7"]["p_neg_r_all"] * 100,
    c_rgz["sn7"]["p_neg_g_all"] * 100,
    c_rgz["sn7"]["p_neg_z_all"] * 100,
    c_rgz["sn7"]["p_neg_any"] * 100,
]
v10 = [
    c_rgz["sn10"]["p_neg_r_lt245"] * 100,
    c_rgz["sn10"]["p_neg_r_all"] * 100,
    c_rgz["sn10"]["p_neg_g_all"] * 100,
    c_rgz["sn10"]["p_neg_z_all"] * 100,
    c_rgz["sn10"]["p_neg_any"] * 100,
]
x = np.arange(len(cats))
w = 0.36
ax.bar(x - w / 2, v7, width=w, color="#1f5a8a", label=r"$\mathrm{S/N}_{rgz} \geq 7$")
ax.bar(x + w / 2, v10, width=w, color="#7ab0d4", label=r"$\mathrm{S/N}_{rgz} \geq 10$")
for xi, a, b in zip(x, v7, v10):
    ax.text(xi - w / 2 - 0.03, a + 0.018, f"{a:.2f}%", ha="center", va="bottom", fontsize=7.0, color="#1f5a8a")
    ax.text(xi + w / 2 + 0.03, b + 0.018, f"{b:.2f}%", ha="center", va="bottom", fontsize=7.0, color="#4a7fa5")
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=8.5)
ax.set_ylabel("Share of passing $r+g+z$ galaxies (%)")
ax.set_ylim(0, 0.85)
ax.set_title("Row 12: CLAUDS+HSC ELAIS-N1 census\n($g$ dropouts $5.3\\times$ more common than $r$)", fontsize=9.5)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# --- Panel B: Row 12 paired Delta m (ShapePipe unsigned - DES signed s2n) ---
ax = axes[1]
t12 = r12["tests"]
labels_12 = [
    "ELAIS-N1 $r+g+z$\n($r < 24.5$, S/N>7)",
    "ELAIS-N1 $r+g+z$\n(all faint, S/N>7)",
    "ELAIS-N1 $r+g+z$\n($r \\geq 24.5$, S/N>7)",
    "Pure $g$-drop $r+g+z$\n(51% $F_g<0$, S/N>7)",
    "Pure $g$-drop rot45\n(51% $F_g<0$, S/N>7)",
    "Pure $r$-drop $r+z$\n(50% $F_r<0$, S/N>7)",
    "Pure $r$-drop $r+g+z$\n(61% neg, S/N>7)",
]
keys_12 = [
    ("elais_n1_faint_rgz_lt245", "sn7"),
    ("elais_n1_faint_rgz_all", "sn7"),
    ("elais_n1_faint_rgz_ge245", "sn7"),
    ("g_drop_rgz_sn0", "sn7"),
    ("g_drop_rgz_sn0_rot45", "sn7"),
    ("r_drop_rz_sn0", "sn7"),
    ("r_drop_rgz_sn0", "sn7"),
]
vals_12 = [t12[k][c]["dm_sp_minus_s2n_signed"]["val_1e3"] for k, c in keys_12]
errs_12 = [t12[k][c]["dm_sp_minus_s2n_signed"]["err_1e3"] for k, c in keys_12]
y12 = np.arange(len(labels_12))[::-1]
ax.axvspan(-1.0, 1.0, color="#e8f3ea", alpha=0.85, label=r"$\pm 1 \times 10^{-3}$ budget")
ax.axvline(0.0, color="#444444", lw=0.9, ls="--")
colors_12 = ["#1f5a8a"] * 3 + ["#c45b28"] * 4
for yi, v, e, col in zip(y12, vals_12, errs_12, colors_12):
    ax.errorbar(v, yi, xerr=e, fmt="o", color=col, capsize=3, ms=5.5, lw=1.4)
ax.set_yticks(y12)
ax.set_yticklabels(labels_12, fontsize=8.0)
ax.set_xlabel(r"$\Delta m\,(\mathrm{S/N}_{\rm SP} - \mathrm{S/N}_{\rm signed})\;[10^{-3}]$")
ax.set_xlim(-22, 32)
ax.set_title("Row 12: Negative-flux S/N bias\n(self-calibrated by metadetect $R_S$)", fontsize=9.5)
ax.legend(frameon=False, fontsize=8.0, loc="upper right")

# --- Panel C: Row 6 paired Delta m (ShapePipe shared 0.5" stamp - DES per-image recut) ---
ax = axes[2]
t6 = r6["tests"]
nl6 = r6["noiseless_large_offset"]
labels_6 = [
    "Faint small $r$-only\n(S/N>10, p90=0.003\")",
    "Faint small $r+g+z$\n(S/N>10, p90=0.002\")",
    "Faint small rot45\n(S/N>10, p90=0.001\")",
    "Large $T/T_{\\rm PSF}\\leq 9$\n(natural, p90=0.003\")",
    "Large noiseless\n(forced 0.50\" offset)",
    "Q1 0.6–2.0\" blends\n($r+g+z$, S/N>7)",
    "Q1 0.6–2.0\" blends\n($r+g+z$, S/N>10)",
    "Q1 0.6–2.0\" rot45\n($r+g+z$, S/N>10)",
]
vals_6 = [
    t6["iso_faint_r"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
    t6["iso_faint_rgz"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
    t6["iso_faint_rgz_rot45"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
    t6["large_rgz_natural"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
    nl6["off_0.50"]["dm"],
    t6["blends_06_20_rgz"]["sn7"]["dm_sh_minus_rec"]["val_1e3"],
    t6["blends_06_20_rgz"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
    t6["blends_06_20_rgz_rot45"]["sn10"]["dm_sh_minus_rec"]["val_1e3"],
]
errs_6 = [
    t6["iso_faint_r"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
    t6["iso_faint_rgz"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
    t6["iso_faint_rgz_rot45"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
    t6["large_rgz_natural"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
    0.0,
    t6["blends_06_20_rgz"]["sn7"]["dm_sh_minus_rec"]["err_1e3"],
    t6["blends_06_20_rgz"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
    t6["blends_06_20_rgz_rot45"]["sn10"]["dm_sh_minus_rec"]["err_1e3"],
]
y6 = np.arange(len(labels_6))[::-1]
ax.axvspan(-1.0, 1.0, color="#e8f3ea", alpha=0.85, label=r"$\pm 1 \times 10^{-3}$ budget")
ax.axvline(0.0, color="#444444", lw=0.9, ls="--")
colors_6 = ["#1f5a8a"] * 4 + ["#6b4c9a"] + ["#2d8659"] * 3
for yi, v, e, col in zip(y6, vals_6, errs_6, colors_6):
    ax.errorbar(v, yi, xerr=e, fmt="o", color=col, capsize=3, ms=5.5, lw=1.4)
ax.set_yticks(y6)
ax.set_yticklabels(labels_6, fontsize=8.0)
ax.set_xlabel(r"$\Delta m\,(\mathrm{shared\;0.5''} - \mathrm{per\text{-}image\;recut})\;[10^{-3}]$")
ax.set_xlim(-1.4, 1.4)
ax.set_title("Row 6: Shared 51$\\times$51 stamp bias\n(retired $< 0.1 \\times 10^{-3}$ survey-wide)", fontsize=9.5)
ax.legend(frameon=False, fontsize=8.0, loc="upper right")

plt.tight_layout()
out_png = Path(__file__).parent / "rows6_12_summary.png"
fig.savefig(out_png, dpi=180, bbox_inches="tight")
print(f"Saved {out_png}")
