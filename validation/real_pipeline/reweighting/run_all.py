"""One-command runner reproducing all reweighting tables, closure tests, and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analyze import run_full_analysis
from .plots import generate_all_figures
from .stats import DARK_GRIDS_DIR, REAL_OCC_DIR, build_all_dark_rc2_grids

RESULTS_DIR = Path(__file__).with_name("results")
FIBER_DIR = Path(
    "/home/ubuntu/pando/.felt/unions/shapes/real-pipeline-emulators/real-population-reweighting"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force-dark-stats", action="store_true")
    ap.add_argument(
        "--real-exact-npz",
        type=Path,
        default=REAL_OCC_DIR / "unions_v210_release_line_exact_grids.npz",
    )
    ap.add_argument(
        "--real-stack4-npz",
        type=Path,
        default=REAL_OCC_DIR / "unions_v210_stack4_exact_grids.npz",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=RESULTS_DIR / "reweighting_audit.json",
    )
    ap.add_argument("--fig-dir", type=Path, default=FIBER_DIR)
    args = ap.parse_args()

    build_all_dark_rc2_grids(out_dir=DARK_GRIDS_DIR, force=args.force_dark_stats)
    res = run_full_analysis(
        args.real_exact_npz,
        args.real_stack4_npz,
        out_path=args.out_json,
    )
    figs = generate_all_figures(res, fig_dir=args.fig_dir)
    print(f"[run_all] Wrote {args.out_json} and {len(figs)} figures in {args.fig_dir}")


if __name__ == "__main__":
    main()
