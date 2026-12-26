"""Focused 40s verification of ALL 127 Euclid Q1 <2" r-dropout neighbours (r>=24.5, z<24.0)
with achromatic control and outlier-cleaned paired differences."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "validation/joint_rz_chromatic_blends"))
from run_joint_rz_blends import (  # noqa: E402
    load_euclid_blend_catalog,
    paired_diff,
    run_suite,
    summarize_arm,
)


def main():
    data = load_euclid_blend_catalog()
    rdrop_lt2 = [s for s in data["scenes_lt2"] if any(n["r_drop"] for n in s["nbrs"])]
    arms = [
        ("r_only", "r_only", "r_seg", False, "r_drop"),
        ("rz_achrom", "rz", "r_seg", True, "r_drop"),
        ("rz_true_rseg", "rz", "r_seg", False, "r_drop"),
        ("rz_true_rzseg", "rz", "rz_seg", False, "r_drop"),
        ("rz_true_noseg", "rz", "noseg", False, "r_drop"),
    ]
    print(f"Running ALL {len(rdrop_lt2)} <2\" r-dropout scenes (5 arms)...")
    recs = run_suite(rdrop_lt2, "cross_z", arms, noisy=False, n_workers=2, seed=20261226 + 999)
    out = {a[0]: summarize_arm(recs, a[0], "cross_z", False) for a in arms}
    out["diff_true_vs_achrom"] = paired_diff(recs, "rz_true_rseg", "rz_achrom", "cross_z")
    out["diff_rz_vs_r"] = paired_diff(recs, "rz_true_rseg", "r_only", "cross_z")
    out["diff_rzseg_vs_rseg"] = paired_diff(recs, "rz_true_rzseg", "rz_true_rseg", "cross_z")
    out["diff_rzseg_vs_r"] = paired_diff(recs, "rz_true_rzseg", "r_only", "cross_z")
    for a in arms:
        k = a[0]
        print(f"  {k:15s}: R_cross = {out[k]['val_1e3']:+6.2f} +- {out[k]['err_1e3']:.2f} (e2={out[k]['e2_1e3']:+.2f}, det={out[k]['mean_nbr_det']:.3f})")
    for dk in ("diff_true_vs_achrom", "diff_rz_vs_r", "diff_rzseg_vs_rseg", "diff_rzseg_vs_r"):
        print(f"  {dk:22s}: {out[dk]['diff_1e3']:+6.2f} +- {out[dk]['err_1e3']:.2f} x10^-3 (n={out[dk]['n']})")
    out_path = REPO / "validation/results/joint_rz_rdrop_verify.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
