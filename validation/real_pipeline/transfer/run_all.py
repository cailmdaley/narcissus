"""One-command reproducible driver for Track M (calibration-transfer).

Runs Item 1 diagnostics (all 400 dark-rc2 tiles + 40 Balrog tiles), fits the 5-rung
ladder strictly on dark-rc2 train blocks, evaluates official closure on dark-rc2 test
blocks and Balrog through the referee scorer, runs Item 4 real-UNIONS transfer and
tile targeting, and regenerates all three figures beside the fiber.

Example::

    PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    JAX_COMPILATION_CACHE_DIR=/mnt/cail/unions-emu/jax_cache \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
    uv run --no-project --python 3.12 \
      --with numpy --with pyarrow --with scipy --with jax --with jaxtyping --with matplotlib \
      python -m validation.real_pipeline.transfer.run_all
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .diagnostics import run_item1_diagnostics
from .evaluate import run_closure_suite
from .plots import DEFAULT_FIBER_DIR, DEFAULT_RESULTS_DIR, generate_all_figures
from .real_sky import run_item4_real_sky_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track M calibration-transfer pipeline.")
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output JSON directory."
    )
    parser.add_argument(
        "--fiber-dir", type=Path, default=DEFAULT_FIBER_DIR, help="Output figure directory."
    )
    parser.add_argument(
        "--work-cache-dir",
        type=Path,
        default=Path("/mnt/cail/unions-emu/transfer_cache"),
        help="Cache directory for train stats/pairs and frozen train models.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute train stats, pairs, and all models from scratch in a fresh temp dir.",
    )
    parser.add_argument(
        "--eval-split",
        choices=("val", "test"),
        default="test",
        help="Evaluation split (default: test, scored via referee score_candidate).",
    )
    args = parser.parse_args()

    res_dir: Path = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)

    def _run_with_cache(wcache: Path) -> None:
        item1_path = res_dir / "item1_all400.json"
        run_item1_diagnostics(item1_path, dark_split="all")

        closure_path = res_dir / f"closure_{args.eval_split}.json"
        run_closure_suite(
            eval_split=args.eval_split,
            out_path=closure_path,
            use_referee_scorer=(args.eval_split == "test"),
            item1_json=item1_path,
            work_cache_dir=wcache,
            n_members=5,
            mlp_steps=1000,
            sc_steps=600,
            sc_max_rows=250_000,
        )

        if args.eval_split == "test":
            run_item4_real_sky_analysis(
                closure_test_path=closure_path,
                item1_all400_path=item1_path,
                work_cache_dir=wcache,
                out_path=res_dir / "item4_real_sky.json",
            )
            generate_all_figures(results_dir=res_dir, fiber_dir=args.fiber_dir)

    if args.no_cache:
        with tempfile.TemporaryDirectory(prefix="track_m_cache_") as tmp:
            _run_with_cache(Path(tmp))
    else:
        _run_with_cache(args.work_cache_dir)


if __name__ == "__main__":
    main()
