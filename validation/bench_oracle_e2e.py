"""Stage-by-stage wall-clock profile of the paired 10-arm 6-band ShapePipe pixel oracle.

Runs one synthetic oracle tile (the `syn_000` design of `validate_multiband_oracle.py`)
`--repeat` times and reports, per repeat, the wall seconds spent in catalogue sampling,
rendering, Stages 2-5 (summed over arms; Stage 2 runs concurrently with the GPU stages),
the oracle's wall time, table packing, and Parquet writing. The first
repeat includes JIT compilation; later repeats are steady state. `--dump` writes the
matched per-arm columns of the last repeat to an `.npz` for parity checks between
branches; `--cprofile` writes a cProfile of the last repeat.

    python validation/bench_oracle_e2e.py --repeat 3 --dump ref.npz --out timings.json
"""

from __future__ import annotations

import argparse
import cProfile
import json
import multiprocessing as mp
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_multiband_oracle import (
    SHEAR_STEP,
    _cpu_only_worker,
    _pack_paired_tile_table,
    build_synthetic_tile_specs,
    run_synthetic_oracle_tiles,
)

from narcissus.images.multiband import (
    default_unions_band_conditions,
    render_multiband_tile,
)
from narcissus.images.sampling import (
    UNIONS_BANDS,
    make_multiband_paired_arms,
    sample_multiband_tile,
)
from narcissus.observe import shapepipe_oracle as so


def run_tile(sp, nx: int, out_dir: Path, executor) -> tuple[dict[str, float], dict[str, dict[str, np.ndarray]]]:
    t: dict[str, float] = {}

    def tick(key: str, t0: float) -> float:
        now = time.perf_counter()
        t[key] = t.get(key, 0.0) + now - t0
        return now

    t0 = time.perf_counter()
    num_tid = f"187.{sp.seed % 1000:03d}"
    cat = sample_multiband_tile(
        tile_id=num_tid, nx=nx, ny=nx, seed=sp.seed, gal_density_arcmin2=22.0, star_density_arcmin2=1.8,
        cluster_pair_fraction=sp.cluster_pair_fraction, include_faint_bg=(sp.faint_bg_density > 0.0),
        faint_bg_density_arcmin2=sp.faint_bg_density, bulge_disc=True,
    )
    cond = default_unions_band_conditions(
        tile_id=num_tid, seeing_r=sp.seeing_r, psf_g1_r=sp.psf_g1_r, psf_g2_r=sp.psf_g2_r,
        depth_shift_mag=sp.depth_shift_mag, zenith_deg=sp.zenith_deg, parallactic_rad=sp.parallactic_rad,
        cirrus_rms_r_ujy_arcsec2=sp.cirrus_rms, stray_light_amp_ujy_arcsec2=sp.stray_light_amp,
        psf_fit_noise_var=sp.psf_fit_noise_var, use_chromatic_psf=True,
    )
    cfg = so.SelfContainedConfig(
        detection_mode=sp.detection_mode, counter_psf_strength=sp.counter_psf_strength,
        mit_chromatic_psf=sp.mit_chromatic_psf, mit_star_split=sp.mit_star_split,
        mit_matched_snr=sp.mit_matched_snr, mit_fixnoise=sp.mit_fixnoise, mit_homog_psf=sp.mit_homog_psf,
        mit_tractor_sky=sp.mit_tractor_sky,
    )
    arms = make_multiband_paired_arms(cat, dg=SHEAR_STEP, include_g2=True, include_rot90=True, shear_positions=False)
    t0 = tick("sample", t0)

    def render(aname, cat_a):
        t_r = time.perf_counter()
        ti = render_multiband_tile(cat_a, cond, arm_name=aname)
        t["render"] = t.get("render", 0.0) + time.perf_counter() - t_r
        return ti

    matched, ti_ns = so.run_paired_arms_oracle(
        arms, render, cond=cond, ebv=float(np.mean(cat.ebv)), seed=sp.seed, cfg=cfg, executor=executor
    )
    t0 = tick("oracle_wall", t0)
    for aname, d in matched.items():
        tim = d.pop("timings_sec")
        for k in ("stage2_det", "stage3_tractor", "stage4_frostz", "stage5_shapes"):
            t[k] = t.get(k, 0.0) + tim[k]
        print(f"  {aname}: " + " ".join(f"{k}={v:.2f}" for k, v in tim.items()), flush=True)
    t0 = time.perf_counter()

    tbl = _pack_paired_tile_table(
        tile_id=sp.tile_id, split=sp.split, bg_mode="synthetic", arms_matched=matched, tile_img_ns=ti_ns,
        cond_meta={
            "fwhm": {b: cond.bands[b].seeing_fwhm for b in UNIONS_BANDS},
            "depth": {b: cond.bands[b].mag5_depth for b in UNIONS_BANDS},
            "cirrus_rms": sp.cirrus_rms, "stray_light_amp": sp.stray_light_amp,
            "psf_fit_noise_var": sp.psf_fit_noise_var,
        }, cfg=cfg,
        zenith_deg=sp.zenith_deg, parallactic_rad=sp.parallactic_rad,
    )
    t0 = tick("pack", t0)
    pq.write_table(tbl, out_dir / f"bench_{sp.tile_id}.parquet", compression="zstd")
    tick("parquet", t0)
    t["wall"] = t["sample"] + t["oracle_wall"] + t["pack"] + t["parquet"]
    t["n_truth"] = len(cat.x_px)
    t["n_rows"] = tbl.num_rows
    return t, matched


def stream_bench(args, executor) -> None:
    """Throughput of the production tile runner (tiles pipelined one deep) over the first N specs."""
    import jax

    i_shard, n_shard = (int(v) for v in args.shard.split("/"))
    specs = build_synthetic_tile_specs(40)[: args.stream][i_shard::n_shard]
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    run_synthetic_oracle_tiles(specs, args.workdir, nx=args.nx, ny=args.nx, overwrite=True, executor=executor)
    wall = time.perf_counter() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    done = {t["tile_id"]: t["wall_sec"] for t in json.loads((args.workdir / "manifest.json").read_text())["tiles"]}
    walls = [done[sp.tile_id] for sp in specs]
    st = jax.devices()[0].memory_stats() or {}
    out = {
        "device": str(jax.devices()[0]), "workers": args.workers, "n_tiles": len(specs), "wall": wall,
        "tile_walls": walls, "steady_s_per_tile": float(np.median(walls[1:])) if len(walls) > 1 else walls[0],
        "main_cpu_s": (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime),
        "peak_rss_gb": ru1.ru_maxrss / 1e6, "peak_vram_gb": st.get("peak_bytes_in_use", 0) / 1e9,
    }
    print(json.dumps(out))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=0, help="index into build_synthetic_tile_specs()")
    ap.add_argument("--nx", type=int, default=2048)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--cprofile", type=Path, default=None)
    ap.add_argument("--workdir", type=Path, default=Path("."))
    ap.add_argument("--workers", type=int, default=0, help="Stage 2 processes (0 = one background thread)")
    ap.add_argument("--shard", default="0/1", help="with --stream: run tiles i::k as 'i/k'")
    ap.add_argument("--stream", type=int, default=0, help="stream the first N oracle tiles through the production runner")
    args = ap.parse_args()
    executor = (
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_cpu_only_worker)
        if args.workers > 0 else None
    )

    import jax

    if args.stream:
        stream_bench(args, executor)
        return
    sp = build_synthetic_tile_specs(40)[args.tile]
    rows = []
    for r in range(args.repeat):
        prof = cProfile.Profile() if (args.cprofile and r == args.repeat - 1) else None
        if prof:
            prof.enable()
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        t, matched = run_tile(sp, args.nx, args.workdir, executor)
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        t["main_cpu_s"] = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
        # Pool workers are single-threaded, so their CPU seconds equal their Stage 2 wall seconds
        t["core_s"] = t["main_cpu_s"] + (t["stage2_det"] if executor is not None else 0.0)
        if prof:
            prof.disable()
            prof.dump_stats(str(args.cprofile))
        t["repeat"] = r
        t["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        try:
            st = jax.devices()[0].memory_stats() or {}
            t["peak_vram_gb"] = st.get("peak_bytes_in_use", 0) / 1e9
        except (RuntimeError, AttributeError, NotImplementedError):  # CPU backend has no memory_stats
            t["peak_vram_gb"] = 0.0
        rows.append(t)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()}), flush=True)
    if args.out:
        args.out.write_text(json.dumps({"device": str(jax.devices()[0]), "tile": sp.tile_id, "rows": rows}, indent=1))
    if args.dump:
        flat = {}
        for aname, d in matched.items():
            for k, v in d.items():
                v = np.asarray(v)
                if v.dtype != object:
                    flat[f"{aname}/{k}"] = v
        np.savez_compressed(args.dump, **flat)


if __name__ == "__main__":
    main()
