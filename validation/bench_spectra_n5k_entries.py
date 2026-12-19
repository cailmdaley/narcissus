"""Time and score the LSST DESC N5K challenge entries (FKEM, Levin, MATTER) as submitted.

Each entry runs from a copy of the N5K repository (``$N5K_ENTRIES``, default ``$N5K_DIR``)
whose compiled parts are already built (``libfftlogx``, ``levinpower``, ``matterlib``) and
whose Python carries the mechanical CCL 3 / NumPy 2 / SciPy fixes listed in
``docs/validation/landscape/spectra.md``. The entry reads the authors' configuration file and
N5K's precomputed kernels; ``run()`` is timed as N5K's ``timer.py`` does (set-up excluded, one
first call, then ``--niter`` repeats; the median of the repeats is the reported time). Accuracy
is the spurious chi^2 against both benchmark sets the challenge shipped
(``tests/benchmarks_nl_full``, used for the paper, and ``tests/benchmarks_nl``, the default of
its ``benchmarker.py``), computed with N5K's own tester class, over all multipoles and over
ell <= 200. Peak memory is read before the scoring imports JAX. Rows go to
``validation/results/landscape/spectra.json``.

    sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=1:00:00 \\
        validation/slurm/run.sh python validation/bench_spectra_n5k_entries.py --entry Levin --config confs/config_levin.yml
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = {"FKEM": "N5K FKEM entry", "Levin": "N5K Levin entry", "MATTER": "N5K MATTER entry"}


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--entry", required=True, choices=list(CODE))
    p.add_argument("--config", required=True, help="configuration file, relative to the N5K copy")
    p.add_argument("--label", default=None, help="configuration label for the code name (default: the file stem)")
    p.add_argument("--niter", type=int, default=10)
    args = p.parse_args()

    n5k_dir = Path(os.environ.get("N5K_ENTRIES", os.environ["N5K_DIR"])).resolve()
    os.chdir(n5k_dir)  # the entries read input/ relative to the repository root
    sys.path[:0] = [str(n5k_dir), str(n5k_dir / "fftlogx")]
    import n5k
    import yaml

    config = yaml.safe_load(open(args.config))
    config["output_prefix"] = tempfile.mkdtemp() + "/out"
    calc = n5k.n5k_calculator_from_name(args.entry)(config)
    t0 = time.perf_counter()
    calc.setup()
    t_setup = time.perf_counter() - t0
    ts = []
    for _ in range(args.niter + 1):
        t0 = time.perf_counter()
        calc.run()
        ts.append(time.perf_counter() - t0)
        print(f"t = {ts[-1]:.4f} s", flush=True)
    cls = (calc.cls_gg.copy(), calc.cls_gs.copy(), calc.cls_ss.copy())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    calc.teardown()
    first, steady, mean = ts[0], float(np.median(ts[1:])), float(np.mean(ts[1:]))

    # Score with N5K's tester (its noise, fsky 0.4 and mode counting) on both benchmark sets
    chi2 = {}
    for name, prefix in [("full", "tests/benchmarks_nl_full"), ("nl", "tests/benchmarks_nl")]:
        ct = n5k.N5KCalculatorTester({"output_prefix": config["output_prefix"], "benchmark_prefix": prefix})
        ct.setup()
        clicl = np.einsum("lik,lkj->lij", ct._cls_to_matrix(*cls) - ct.cls_mat, ct.cls_imat)
        per_ell = ct.fsky * ct.get_nmodes_fullsky() * np.einsum("lik,lki->l", clicl, clicl)
        chi2[name] = (float(per_ell.sum()), float(per_ell[ct.ls <= 200].sum()))

    sys.argv[0] = str(Path(sys.argv[0]).relative_to(ROOT) if Path(sys.argv[0]).is_absolute() else sys.argv[0])
    sys.path.insert(0, str(ROOT / "validation"))
    import pyccl
    from bench_spectra import OUT, rows_for

    label = args.label or Path(args.config).stem
    threads = os.environ.get("OMP_NUM_THREADS", "unset")
    version = {
        "FKEM": f"N5K {git_head(n5k_dir)}, pyccl {pyccl.__version__}",
        "Levin": f"N5K {git_head(n5k_dir)}, levinpower {git_head(Path(os.environ.get('LEVINPOWER_SRC', n5k_dir)))}, pyccl {pyccl.__version__}",
        "MATTER": f"N5K {git_head(n5k_dir)}, pyccl {pyccl.__version__}",
    }[args.entry]
    note = (
        f"challenge entry as submitted, authors' configuration {args.config}; N5K precomputed kernels (tracers_from_kernels); "
        f"OMP_NUM_THREADS={threads}; set-up {t_setup:.2f} s not timed; run() first call {first:.3f} s, "
        f"then median of {args.niter} repeats (mean {mean:.3f} s); Delta chi^2 against tests/benchmarks_nl_full "
        f"{chi2['full'][0]:.3f} (ell <= 200: {chi2['full'][1]:.3f}), against tests/benchmarks_nl {chi2['nl'][0]:.3f} "
        f"(ell <= 200: {chi2['nl'][1]:.3f}), N5K tester noise"
    )
    timings = {"wall_time_data_vector": (steady, "s"), "wall_time_first_call": (first, "s"), "wall_time_setup": (t_setup, "s")}
    rows = rows_for(f"{CODE[args.entry]} ({label})", version, timings, chi2["full"][0], note)
    extra = {
        "n5k_spurious_chi2_ell_le_200": chi2["full"][1],
        "n5k_spurious_chi2_benchmarks_nl": chi2["nl"][0],
        "n5k_spurious_chi2_benchmarks_nl_ell_le_200": chi2["nl"][1],
    }
    base = {k: v for k, v in rows[0].items() if k not in ("metric", "value", "units")}
    rows += [dict(base, metric=m, value=v, units="dimensionless") for m, v in extra.items()]
    for r in rows:
        if r["metric"] == "peak_rss":
            r["value"] = rss
    print(f"{rows[0]['code']}: first {first:.3f} s, median {steady:.4f} s, mean {mean:.4f} s, setup {t_setup:.2f} s, "
          f"peak {rss:.0f} MB; chi2 full {chi2['full']}, nl {chi2['nl']}", flush=True)

    existing = json.loads(OUT.read_text()) if OUT.exists() else []
    keep = [r for r in existing if not (r["code"] == rows[0]["code"] and r["hardware"] == rows[0]["hardware"])]
    OUT.write_text(json.dumps(keep + rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
