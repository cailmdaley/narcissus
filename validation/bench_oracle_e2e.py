"""Stage-by-stage wall-clock profile of the paired 10-arm 6-band ShapePipe pixel oracle.

Runs one synthetic oracle tile (the `syn_000` design of `validate_multiband_oracle.py`)
`--repeat` times and reports, per repeat, the wall seconds spent in catalogue sampling,
rendering, Stages 2-5, truth matching, table packing, and Parquet writing. The first
repeat includes JIT compilation; later repeats are steady state. `--dump` writes the
matched per-arm columns of the last repeat to an `.npz` for parity checks between
branches; `--cprofile` writes a cProfile of the last repeat.

    python validation/bench_oracle_e2e.py --repeat 3 --dump ref.npz --out timings.json
"""

from __future__ import annotations

import argparse
import cProfile
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_multiband_oracle import SHEAR_STEP, _pack_paired_tile_table, build_synthetic_tile_specs  # noqa: E402

from narcissus.images.multiband import default_unions_band_conditions, render_multiband_tile  # noqa: E402
from narcissus.images.sampling import UNIONS_BANDS, make_multiband_paired_arms, sample_multiband_tile  # noqa: E402
from narcissus.observe import shapepipe_oracle as so  # noqa: E402


def run_tile(sp, nx: int, out_dir: Path) -> tuple[dict[str, float], dict[str, dict[str, np.ndarray]]]:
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

    ebv_mean = float(np.mean(cat.ebv))
    matched: dict[str, dict[str, np.ndarray]] = {}
    ti_ns = None
    n_det = 0
    for aname, cat_a in arms.items():
        ti = render_multiband_tile(cat_a, cond, arm_name=aname)
        t0 = tick("render", t0)
        if aname == "noshear":
            ti_ns = ti
        res = so.run_five_stage_oracle(ti, cond=cond, ebv=ebv_mean, seed=sp.seed, cfg=cfg)
        for k in ("stage2_det", "stage3_tractor", "stage4_frostz", "stage5_shapes"):
            t[k] = t.get(k, 0.0) + res.timings_sec[k]
        n_det += len(res.stage2.object_id)
        t0 = time.perf_counter()
        matched[aname] = so.match_oracle_to_truth(cat_a, res, match_radius_arcsec=cfg.match_radius_arcsec)
        t0 = tick("match", t0)
        print(f"  {aname}: n_det={len(res.stage2.object_id)} " + " ".join(f"{k}={v:.2f}" for k, v in res.timings_sec.items()), flush=True)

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
    t["total"] = sum(v for k, v in t.items())
    t["n_det_arms"] = n_det
    t["n_truth"] = len(cat.x_px)
    t["n_rows"] = tbl.num_rows
    return t, matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=0, help="index into build_synthetic_tile_specs()")
    ap.add_argument("--nx", type=int, default=2048)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--cprofile", type=Path, default=None)
    ap.add_argument("--workdir", type=Path, default=Path("."))
    args = ap.parse_args()

    import jax

    sp = build_synthetic_tile_specs(40)[args.tile]
    rows = []
    for r in range(args.repeat):
        prof = cProfile.Profile() if (args.cprofile and r == args.repeat - 1) else None
        if prof:
            prof.enable()
        t, matched = run_tile(sp, args.nx, args.workdir)
        if prof:
            prof.disable()
            prof.dump_stats(str(args.cprofile))
        t["repeat"] = r
        t["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        try:
            st = jax.devices()[0].memory_stats() or {}
            t["peak_vram_gb"] = st.get("peak_bytes_in_use", 0) / 1e9
        except Exception:  # CPU backend has no memory_stats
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
