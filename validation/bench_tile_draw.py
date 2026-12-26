"""Profile and verify pixel parity for Narcissus tile drawing.

Measures wall time, CPU time, and peak RSS across every stage of drawing a five-band
calibration tile (`truth.py`, `draw.py` / `ChipDrawer` / `fast_jax.py`, SWarp coaddition,
`draw_coadd.py`, `hsc_psf.py`, `gaia_pair.py`) and checks pixel differences and noiseless
galaxy shear response against a saved baseline reference.

Examples
--------
Micro-profile (one block truth, one exposure PSF, cold+warm chips, one coadd patch per
PSF family, and noiseless shear response) and save reference arrays:

    python validation/bench_tile_draw.py --mode micro \\
        --block /n08data/cdaley/fixed-tiles/set/blocks/00.json \\
        --prior /n17data/cdaley/scratch/psf-leakage-sims/results/residual_prior.npz \\
        --rays /n17data/cdaley/scratch/sim-masking/rays/library/cosmic_rays.npz \\
        --donor 254.289 --real /n23data1/cdaley/unions-real-sky/tiles \\
        --catalogue /n23data1/cdaley/unions-pipeline/runs/whole_sky_real_before/shard_000/products/tiles/25/254.289/final_cat-254.289.hdf5 \\
        --out /n08data/cdaley/faster-draw-bench/baseline_micro

Compare a modified checkout against the saved baseline:

    python validation/bench_tile_draw.py --mode micro ... --out .../opt_micro --compare .../baseline_micro

End-to-end 1-tile 5-band CLI benchmark on J cores:

    python validation/bench_tile_draw.py --mode e2e -j 8 ... --out .../baseline_e2e
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LEAKAGE_DIR = REPO / "validation" / "leakage_sims"
BIAS_DIR = REPO / "validation" / "default_shear_bias"
CALIB_DIR = REPO / "validation" / "calibration_tiles"
for d in (REPO / "src", LEAKAGE_DIR, BIAS_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@contextmanager
def _timer(record: dict, name: str):
    t0 = time.perf_counter()
    c0 = time.process_time()
    yield
    record[name] = {
        "wall_s": round(time.perf_counter() - t0, 4),
        "cpu_s": round(time.process_time() - c0, 4),
        "rss_mb": round(_rss_mb(), 1),
    }


def _host_info() -> dict:
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = os.environ.get("BENCH_GIT_SHA", "unknown")
    return {
        "hostname": platform.node(),
        "cpu_model": cpu_model,
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "git_sha": git_sha,
    }


def _compare_arrays(ref: np.ndarray, cur: np.ndarray, *, rms: float | None = None) -> dict:
    ref_a = np.asarray(ref)
    cur_a = np.asarray(cur)
    exact = bool(np.array_equal(ref_a, cur_a))
    diff = cur_a.astype(np.float64) - ref_a.astype(np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms_diff = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    out = {
        "shape": list(cur_a.shape),
        "dtype": str(cur_a.dtype),
        "exact": exact,
        "max_abs": max_abs,
        "rms_diff": rms_diff,
    }
    if rms is not None and rms > 0:
        out["max_abs_over_rms"] = max_abs / float(rms)
        out["rms_diff_over_rms"] = rms_diff / float(rms)
    return out


def _measure_noiseless_response(
    drawer,
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    hlr: np.ndarray,
    n_ser: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    dist: np.ndarray,
    *,
    shear_step: float = 0.025,
) -> dict:
    """Noiseless galaxy shear response R11 via HSM adaptive moments on real chip PSF."""
    import galsim
    from narcissus.images.chip import stamp_index
    from narcissus.images.morphology import shear_ellipticity

    size = stamp_index(25.0 - 2.5 * np.log10(np.maximum(flux, 1e-12)), hlr)
    g1_means = []
    for g_step in (+shear_step, -shear_step):
        g1, g2 = shear_ellipticity(e1, e2, g_step, 0.0)
        meas = []
        for idx, _pixels, light in drawer.stamps(
            x, y, flux, size, (hlr, n_ser, g1, g2), distortion=dist
        ):
            mom = galsim.hsm.FindAdaptiveMom(
                galsim.ImageD(np.asarray(light, dtype=np.float64), scale=1.0),
                strict=False,
            )
            if mom.moments_status == 0:
                meas.append((int(idx), float(mom.observed_shape.g1), float(mom.observed_shape.g2)))
        g1_means.append(dict((i, (a, b)) for i, a, b in meas))
    common = sorted(set(g1_means[0]) & set(g1_means[1]))
    g1_p = np.array([g1_means[0][i][0] for i in common])
    g1_m = np.array([g1_means[1][i][0] for i in common])
    r11 = float(np.mean(g1_p - g1_m) / (2.0 * shear_step))
    return {"n_gal": len(common), "r11": r11, "mean_g1_p": float(np.mean(g1_p)), "mean_g1_m": float(np.mean(g1_m))}


def run_micro(args) -> dict:
    from astropy.io import fits
    import galsim
    from astropy.wcs import WCS

    import block as blk
    from fit_residual_prior import load as load_val
    from narcissus.images.chip import ChipDrawer, stamp_index
    from narcissus.images.delivered import as_delivered, cosmic_rays
    from narcissus.images.fast_jax import psf_basis_kspace
    from narcissus.images.five_band import draw_coadd as coadd_mod
    from narcissus.images.five_band import draw_r as draw_mod
    from narcissus.images.five_band import truth as truth_mod
    from narcissus.images.morphology import bulge_disk_parameters
    from narcissus.images.pairing import noise_sign
    from narcissus.images.psf.chromatic import (
        chip_psf_trace_arcsec2,
        megacam_chromatic_distortion,
    )
    try:
        from shapepipe.modules.jax_psf_package.colour_term import (
            exposure_geometry_from_header as exposure_observing_geometry,
        )
    except ImportError:
        from narcissus.images.psf.chromatic import exposure_observing_geometry
    from narcissus.images.psf.residual_draw import ResidualPrior, draw_residual_grids
    from narcissus.images.psf.star_residuals import interp_grid
    from narcissus.images.psf.wings import smooth_wings
    from narcissus.survey.surveys.unions_conditions import PsfExModel, usable_chips

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.compare) if args.compare else None
    timings: dict[str, dict] = {}
    parity: dict[str, dict] = {}

    cfg_raw = json.loads(Path(args.block).read_text())
    cfg_draw = cfg_raw | {
        "rays": args.rays,
        "bright_stars": "",
        "achromatic": False,
        "single_component": False,
        "swarp": args.swarp,
    }
    cfg_draw["rms"] = {e: [r / blk.FAINT_LIGHT for r in rms] for e, rms in cfg_draw["rms"].items()}

    # 1. Profile truth.py sub-steps on the block -------------------------------------------------
    t_truth: dict = {}
    truth_path = out_dir / "truth.npz"
    counts_path = truth_mod.resolve_counts_path(cfg_raw)
    with _timer(t_truth, "total"):
        centre = np.mean(cfg_raw["tile_centres"], 0)
        plane = truth_mod.tangent_plane(*centre)
        patch = truth_mod.tangent_plane(*cfg_raw["patch_centre"])
        chips = [np.array(c) for c in cfg_raw["exposure_corners"].values()]
        half = max(np.abs(plane.all_world2pix(c, 0)).max() for c in chips) + 0.05

        with _timer(t_truth, "read_skills"):
            g = truth_mod.read_skills(cfg_raw["skills"], cfg_raw["patch_centre"], half)
        with _timer(t_truth, "wcs_patch"):
            x, y = patch.all_world2pix(np.stack([g.pop("ra"), g.pop("dec")], 1), 0).T
        with _timer(t_truth, "like_deep_counts"):
            counts_table = np.load(counts_path)
            g, x, y = truth_mod.like_deep_counts(g, x, y, counts_table, np.random.default_rng([cfg_raw["seed"], 2]))
        with _timer(t_truth, "near_exposures"):
            keep = truth_mod.near_exposures(plane, x, y, chips)
            g = {k: v[keep] for k, v in g.items()}
            x, y = x[keep] * 3600, y[keep] * 3600
        q = np.clip(g["Q"], 0.05, 1.0)
        hlr = g["RE"] * np.sqrt(q)
        sersic_n = np.clip(g["N"], 0.3, 6.2)
        e = (1 - q) / (1 + q)
        e1, e2 = e * np.cos(np.radians(2 * g["PA"])), e * np.sin(np.radians(2 * g["PA"]))
        with _timer(t_truth, "bulge_disk_parameters"):
            bd = bulge_disk_parameters(hlr, sersic_n, q, g["PA"])
            disk_e = (bd["disk_e1"], bd["disk_e2"])
            bulge_e = (bd["bulge_e1"], bd["bulge_e2"])
        with _timer(t_truth, "shears_fof_and_groups"):
            group, columns, layers, arms = truth_mod.shears(
                x, y, e1, e2, 10 ** (-0.4 * (g["MAG"] - 30)), g["MAG"], g["Z"], disk=disk_e, bulge=bulge_e
            )
        size = np.bincount(group)[group]
        gal = dict(
            X0=x, Y0=y, MAG=g["MAG"], Z=g["Z"], HLR=hlr, N=sersic_n, G1=e1, G2=e2,
            GROUP_SIZE=size, SKILLS_INDEX=g["SKILLS_INDEX"],
            BULGE_FRAC=bd["bulge_frac_r"], BULGE_HLR=bd["bulge_hlr"], DISK_HLR=bd["disk_hlr"],
            BULGE_N=bd["bulge_n"], DISK_N=bd["disk_n"],
            DISK_G1=bd["disk_e1"], DISK_G2=bd["disk_e2"], BG1=bd["bulge_e1"], BG2=bd["bulge_e2"],
        ) | columns
        with _timer(t_truth, "like_deep_colors"):
            gal |= truth_mod.like_deep_colors(g["MAG"], g["Z"], sersic_n, counts_table, np.random.default_rng([cfg_raw["seed"], 4]))
        gal = {k: v.astype("i4" if v.dtype.kind == "i" else "f4") for k, v in gal.items()}
        with _timer(t_truth, "sample_stars"):
            rng = np.random.default_rng([cfg_raw["seed"], 1])
            n_st = rng.poisson(cfg_raw["star_density"] * (2 * half) ** 2)
            sx_s, sy_s = rng.uniform(-half, half, (2, n_st))
            on = truth_mod.near_exposures(plane, sx_s, sy_s, chips)
            _pop, star_cols = truth_mod.sample_stars(cfg_raw, int(on.sum()), rng, with_colors=True)
        with _timer(t_truth, "savez_truth"):
            np.savez(
                truth_path,
                **{f"gal_{k}": v for k, v in gal.items()},
                arms=json.dumps(dict(layers=layers, arms=arms)),
                centre=centre,
                star_X=(sx_s[on] * 3600).astype("f4"),
                star_Y=(sy_s[on] * 3600).astype("f4"),
                **{f"star_{k}": v for k, v in star_cols.items()},
            )
    timings["truth"] = t_truth

    if ref_dir and (ref_dir / "truth.npz").exists():
        ref_t = np.load(ref_dir / "truth.npz")
        cur_t = np.load(truth_path)
        truth_diffs = {}
        for k in ref_t.files:
            if ref_t[k].dtype.kind in ("U", "S", "O"):
                truth_diffs[k] = {"exact": bool(str(ref_t[k]) == str(cur_t[k]))}
            else:
                truth_diffs[k] = _compare_arrays(ref_t[k], cur_t[k])
        parity["truth_exact_all"] = all(v["exact"] for v in truth_diffs.values())
        parity["truth_non_exact"] = {k: v for k, v in truth_diffs.items() if not v["exact"]}

    # 2. Profile exposure_psf on 1 exposure ------------------------------------------------------
    exp = list(cfg_draw["rms"])[0]
    t_psf: dict = {}
    stars_val = load_val(f"{blk.K}/kit/trial/val.npz")
    prior = dict(np.load(args.prior))
    stars_val = {k: v[stars_val["exposure"] == int(exp)] for k, v in stars_val.items()}
    psf_dir = out_dir / "truepsf"
    psf_dir.mkdir(exist_ok=True)
    psf_path = psf_dir / f"{exp}.npz"
    with _timer(t_psf, "total_exposure_psf"):
        psf_data = draw_mod.exposure_psf(exp, cfg_draw, prior, stars_val, smooth=True)
        np.savez(psf_path, **psf_data)

    # Also sub-profile exposure_psf components
    with _timer(t_psf, "kit_load_and_wcs"):
        kit = np.load(f"{blk.K}/kit/exp/{exp}.npz")
        heads_list = [blk.chip_header(t) for t in kit["heads"][1:]]
        wcs_list = [WCS(h) for h in heads_list]
    with _timer(t_psf, "psfex_parse_and_usable"):
        models = {
            c: PsfExModel.from_hdul(fits.HDUList.fromstring(kit[f"psf{c}"].tobytes()))
            for c in range(40)
            if f"psf{c}" in kit.files and kit[f"psf{c}"].size
        }
        good = usable_chips(models)
        common = max({models[c].basis.shape for c in good}, key=[models[c].basis.shape for c in good].count)
        good = [c for c in good if models[c].basis.shape == common]
        centre_e = np.array([w.all_pix2world([[blk.NX / 2, blk.NY / 2]], 1)[0] for w in wcs_list])
        plane_e = truth_mod.tangent_plane(*centre_e.mean(0))
        at_e = plane_e.all_world2pix(centre_e, 0)
        source = np.array([good[int(np.argmin(np.hypot(*(at_e[good] - at_e[c]).T)))] for c in range(40)])
    with _timer(t_psf, "draw_residual_grids"):
        def focal(w):
            return lambda xx, yy: plane_e.all_world2pix(w.all_pix2world(np.stack([xx, yy], 1), 1), 0) * 60.0
        m = (stars_val["exposure"] == int(exp)) & np.isin(stars_val["ccd"], good)
        _grids = draw_residual_grids(
            {k: stars_val[k][m] for k in ("x1", "y1", "ccd", "snr", "d")},
            {c: focal(w) for c, w in enumerate(wcs_list)},
            tuple(ResidualPrior(**json.loads(str(prior[f"prior_{k}"]))) for k in "et"),
            static=dict(enumerate(prior["static"])),
            seed=[cfg_draw["seed"], int(exp), 7],
        )
    with _timer(t_psf, "smooth_wings_40"):
        _smooth_b = [smooth_wings(models[c].basis) for c in source]
    timings["exposure_psf"] = t_psf

    if ref_dir and (ref_dir / "truepsf" / f"{exp}.npz").exists():
        ref_p = np.load(ref_dir / "truepsf" / f"{exp}.npz")
        cur_p = np.load(psf_path)
        parity["exposure_psf"] = {k: _compare_arrays(ref_p[k], cur_p[k]) for k in ref_p.files}

    # 3. Profile draw_chip (cold ccd=0, warm ccd=1, detailed breakdown on ccd=1) -----------------
    (out_dir / "tmp").mkdir(exist_ok=True)
    draw_mod.TRUTH = dict(np.load(truth_path))
    draw_mod.LAYERS, draw_mod.ARMS = draw_mod.arms_of(draw_mod.TRUTH, None)
    t_chip: dict = {}
    with _timer(t_chip, "draw_chip_cold_ccd0"):
        r0 = draw_mod.draw_chip((exp, 0, cfg_draw, out_dir))
    with _timer(t_chip, "draw_chip_warm_ccd1"):
        r1 = draw_mod.draw_chip((exp, 1, cfg_draw, out_dir))
    with _timer(t_chip, "draw_chip_warm_ccd2"):
        r2 = draw_mod.draw_chip((exp, 2, cfg_draw, out_dir))
    t_chip["counts_ccd1"] = {"n_gal_all_layers": int(r1[2]), "n_bright_stars": int(r1[3])}

    # Detailed breakdown of one warm chip (ccd=1)
    ccd = 1
    with _timer(t_chip, "sub_npz_loads"):
        psf = dict(np.load(out_dir / f"truepsf/{exp}.npz"))
        heads = np.load(f"{blk.K}/kit/exp/{exp}.npz")["heads"]
        rays_lib = np.load(cfg_draw["rays"])
    with _timer(t_chip, "sub_header_and_wcs"):
        header = blk.chip_header(heads[ccd + 1])
        wcs = WCS(header)
        plane_c = truth_mod.tangent_plane(*draw_mod.TRUTH["centre"])
        zp = header["PHOTZP"]
    with _timer(t_chip, "sub_galsim_wcs_only"):
        _gwcs = galsim.GSFitsWCS(header=header)
        _ = [_gwcs.local(galsim.PositionD(xx, yy)).getMatrix() for xx in (0, blk.NX / 2, blk.NX) for yy in (0, blk.NY / 2, blk.NY)]
    with _timer(t_chip, "sub_psf_basis_kspace_all3"):
        mid = _gwcs.local(galsim.PositionD(blk.NX / 2, blk.NY / 2)).getMatrix()
        b32 = np.asarray(psf["basis"][ccd], np.float32)
        for fft in (128, 256, 512):
            _bk = psf_basis_kspace(b32, mid, fft)
            _bk.block_until_ready()
    with _timer(t_chip, "sub_chipdrawer_init"):
        drawer = ChipDrawer(header, psf["basis"][ccd], psf["frame"][ccd])
    obs_geom = exposure_observing_geometry(header)
    t_psf_val = chip_psf_trace_arcsec2(psf["basis"][ccd, 0])
    flux_fn = lambda mag: 10 ** (-0.4 * (mag.astype(float) - zp))
    error_fn = lambda xx, yy: interp_grid(psf["grids"][ccd], xx, yy)

    with _timer(t_chip, "sub_stars_all"):
        si, sx, sy = draw_mod.on_chip(wcs, plane_c, draw_mod.TRUTH["star_X"], draw_mod.TRUTH["star_Y"])
        smag = draw_mod.TRUTH["star_MAG"][si]
        sdist = error_fn(sx, sy) + megacam_chromatic_distortion(
            draw_mod.TRUTH["star_B_LN"][si], draw_mod.TRUTH["star_V_DCR"][si], ccd, sx, sy, obs_geom, t_psf_val
        )
        stars_canvas = np.zeros((blk.NY, blk.NX), np.float32)
        drawer.add(stars_canvas, sx, sy, flux_fn(smag), np.zeros(len(si), int), distortion=sdist)

    # Profile one arm of galaxies in detail (1p2z)
    cols = draw_mod.LAYERS["1p2z"][0]
    with _timer(t_chip, "sub_on_chip_1arm"):
        gx, gy, gg1, gg2 = (draw_mod.TRUTH[f"gal_{c}"] for c in cols)
        gi, px, py = draw_mod.on_chip(wcs, plane_c, gx, gy)
    with _timer(t_chip, "sub_distortions_1arm"):
        gmag = draw_mod.TRUTH["gal_MAG"][gi]
        gdist = error_fn(px, py) + megacam_chromatic_distortion(
            draw_mod.TRUTH["gal_B_LN"][gi], draw_mod.TRUTH["gal_V_DCR"][gi], ccd, px, py, obs_geom, t_psf_val
        )
    bf = draw_mod.TRUTH["gal_BULGE_FRAC"][gi]
    d_hlr, b_hlr = draw_mod.TRUTH["gal_DISK_HLR"][gi], draw_mod.TRUTH["gal_BULGE_HLR"][gi]
    d_n, b_n = draw_mod.TRUTH["gal_DISK_N"][gi], draw_mod.TRUTH["gal_BULGE_N"][gi]
    dg1, dg2 = draw_mod.TRUTH[f"gal_DISK_{cols[2]}"][gi], draw_mod.TRUTH[f"gal_DISK_{cols[3]}"][gi]
    bg1, bg2 = draw_mod.TRUTH[f"gal_B{cols[2]}"][gi], draw_mod.TRUTH[f"gal_B{cols[3]}"][gi]
    f_tot = flux_fn(gmag)
    size_idx = stamp_index(gmag, np.maximum(d_hlr, b_hlr))
    t_chip["stamp_counts_1arm"] = {f"s{s}": int((size_idx == s).sum()) for s in range(3)}

    gal_canvas = np.zeros((blk.NY, blk.NX), np.float32)
    with _timer(t_chip, "sub_drawer_disk_1arm"):
        drawer.add(gal_canvas, px, py, f_tot * (1.0 - bf), size_idx, (d_hlr, d_n, dg1, dg2), gdist)
    with _timer(t_chip, "sub_drawer_bulge_1arm"):
        drawer.add(gal_canvas, px, py, f_tot * bf, size_idx, (b_hlr, b_n, bg1, bg2), gdist)
    np.save(out_dir / "noiseless_ccd1_1p2z.npy", stars_canvas + gal_canvas)

    with _timer(t_chip, "sub_unit_rng"):
        unit = np.random.default_rng([cfg_draw["seed"], int(exp), ccd]).normal(size=(blk.NY, blk.NX)).astype(np.float32)
    with _timer(t_chip, "sub_noise_sign"):
        bright = smag < draw_mod.STAR_MAG
        _ns = noise_sign((blk.NY, blk.NX), sx[bright] - 1, sy[bright] - 1, draw_mod.STAR_RADIUS)
    with _timer(t_chip, "sub_cosmic_rays"):
        rms_c = cfg_draw["rms"][exp][ccd]
        rays = rms_c * cosmic_rays(rays_lib, np.random.default_rng([cfg_draw["seed"], int(exp), ccd, 1]))
    with _timer(t_chip, "sub_as_delivered_8arms"):
        level = draw_mod.exposure_sky(cfg_draw, exp)
        for _k in range(4):
            _im1 = as_delivered(gal_canvas, rms_c, level, unit)
            _im2 = as_delivered(gal_canvas, rms_c, level, unit, rays)
    with _timer(t_chip, "sub_npy_save_8arms"):
        for _k in range(8):
            np.save(out_dir / f"tmp/bench_tmp_{_k}.npy", _im2)
        for _k in range(8):
            (out_dir / f"tmp/bench_tmp_{_k}.npy").unlink()
    timings["draw_chip"] = t_chip

    # Noiseless shear response on 128 bright galaxies on chip ccd=1
    bright_gal = np.flatnonzero((gmag < 23.0) & (px > 150) & (px < blk.NX - 150) & (py > 150) & (py < blk.NY - 150))[:128]
    resp = _measure_noiseless_response(
        drawer,
        px[bright_gal],
        py[bright_gal],
        f_tot[bright_gal],
        draw_mod.TRUTH["gal_HLR"][gi[bright_gal]],
        draw_mod.TRUTH["gal_N"][gi[bright_gal]],
        draw_mod.TRUTH["gal_G1"][gi[bright_gal]],
        draw_mod.TRUTH["gal_G2"][gi[bright_gal]],
        gdist[bright_gal],
    )
    parity["noiseless_shear_response"] = resp
    if ref_dir and (ref_dir / "summary.json").exists():
        ref_sum = json.loads((ref_dir / "summary.json").read_text())
        if "noiseless_shear_response" in ref_sum.get("parity", {}):
            ref_r11 = ref_sum["parity"]["noiseless_shear_response"]["r11"]
            parity["noiseless_shear_response"]["delta_r11"] = resp["r11"] - ref_r11

    # Compare chip outputs against ref
    if ref_dir:
        rms_c = cfg_draw["rms"][exp][ccd]
        for fname in (
            "noiseless_ccd1_1p2z.npy",
            f"tmp/{exp}-01-1p2z.npy",
            f"tmp/{exp}-01-1p2z-rays.npy",
            f"tmp/{exp}-01-1m2z.npy",
        ):
            if (ref_dir / fname).exists() and (out_dir / fname).exists():
                parity[fname] = _compare_arrays(np.load(ref_dir / fname), np.load(out_dir / fname), rms=rms_c)

    # 4. Profile draw_coadd components (u and z bands) -------------------------------------------
    if args.real and args.catalogue:
        t_coadd: dict = {}
        truth_d = draw_mod.TRUTH
        layers_d, arms_d = draw_mod.LAYERS, draw_mod.ARMS
        header_t = blk.tile_header(cfg_raw["tiles"][0])[0]
        wcs_t = WCS(header_t)
        plane_t = truth_mod.tangent_plane(*truth_d["centre"])
        pixel_t = lambda xx, yy: wcs_t.all_world2pix(plane_t.all_pix2world(np.stack([xx, yy], 1).astype(float) / 3600, 0), 0).T
        centre_t = plane_t.all_world2pix([cfg_raw["tile_centres"][0]], 0)[0] * 3600
        near_t = lambda xx, yy: np.flatnonzero((np.abs(xx - centre_t[0]) < 960) & (np.abs(yy - centre_t[1]) < 960))
        from shapepipe.modules.tractor_package.constants import BAND_ZP
        from narcissus.images.morphology import band_bulge_fraction

        for band in ("u", "i", "z"):
            with _timer(t_coadd, f"read_donor_{band}"):
                donor = coadd_mod.read_donor(args.real, args.donor, band, args.catalogue)
            if band in ("u", "z"):
                coadd_mod.PSF = donor["psf"]
                ig = near_t(truth_d["gal_X0"], truth_d["gal_Y0"])
                gmag_b = truth_d[f"gal_MAG_{band}"][ig]
                rmag = truth_d["gal_MAG"][ig]
                d_hlr_t, b_hlr_t = truth_d["gal_DISK_HLR"][ig], truth_d["gal_BULGE_HLR"][ig]
                gal_t = dict(
                    flux=10 ** (-0.4 * (gmag_b - BAND_ZP[band])),
                    bright=(rmag < 25) | (gmag_b < 24.5),
                    bf=band_bulge_fraction(truth_d["gal_BULGE_FRAC"][ig], band).astype("f4"),
                    d_hlr=d_hlr_t, b_hlr=b_hlr_t,
                    d_n=truth_d["gal_DISK_N"][ig], b_n=truth_d["gal_BULGE_N"][ig],
                    size=stamp_index(np.minimum(rmag, gmag_b), np.maximum(d_hlr_t, b_hlr_t)),
                )
                for arm_name, (parts, _) in arms_d.items():
                    xx, yy, g1_t, g2_t = coadd_mod.galaxies_of(truth_d, layers_d, parts, component="disk")[:, ig]
                    gal_t[arm_name] = np.stack([*pixel_t(xx, yy), g1_t, g2_t])
                    _, _, bg1_t, bg2_t = coadd_mod.galaxies_of(truth_d, layers_d, parts, component="bulge")[:, ig]
                    gal_t[f"b_{arm_name}"] = np.stack([bg1_t, bg2_t])
                ist = near_t(truth_d["star_X"], truth_d["star_Y"])
                stars_t = np.stack([*pixel_t(truth_d["star_X"][ist], truth_d["star_Y"][ist]),
                                    10 ** (-0.4 * (truth_d[f"star_MAG_{band}"][ist] - BAND_ZP[band])), np.zeros(len(ist))])
                names_t = list(arms_d)

                def patch_of(xx, yy):
                    on = (np.abs(xx - coadd_mod.N / 2) < coadd_mod.N / 2 + 128) & (np.abs(yy - coadd_mod.N / 2) < coadd_mod.N / 2 + 128)
                    return np.where(on, np.clip(xx // coadd_mod.PATCH, 0, 7) + 8 * np.clip(yy // coadd_mod.PATCH, 0, 7), -1)

                gi_p = patch_of(*gal_t[names_t[0]][:2])
                si_p = patch_of(*stars_t[:2])
                for b_id, label in ((27, "cold"), (28, "warm")):
                    task = (header_t, b_id % 8 * coadd_mod.PATCH, b_id // 8 * coadd_mod.PATCH,
                            stars_t[:, si_p == b_id], {q: v[..., gi_p == b_id] for q, v in gal_t.items()}, names_t)
                    with _timer(t_coadd, f"patch_{band}_{label}"):
                        _, _, patch_out = coadd_mod.patch(task)
                    if label == "warm":
                        p_file = out_dir / f"patch_{band}_1p2z.npy"
                        np.save(p_file, patch_out["1p2z"])
                        if ref_dir and (ref_dir / p_file.name).exists():
                            sky_rms_b = float(np.sqrt(np.median(donor["depth"]) * donor["scale"]))
                            parity[p_file.name] = _compare_arrays(np.load(ref_dir / p_file.name), patch_out["1p2z"], rms=sky_rms_b)
            if band == "z":
                with _timer(t_coadd, "correlated_noise_10k"):
                    rng_cn = np.random.default_rng([cfg_raw["seed"], 0, ord(band)])
                    _cn = coadd_mod.correlated_noise(rng_cn, donor["correlation"])
            if band == "i":
                with _timer(t_coadd, "steepness_10k"):
                    _st = coadd_mod.steepness(np.zeros((coadd_mod.N, coadd_mod.N), np.float32))
        timings["draw_coadd"] = t_coadd

    # Clean up extra tmp chips except ccd=1 reference files
    for p in (out_dir / "tmp").glob("*.npy"):
        if f"-01-" not in p.name:
            p.unlink()

    summary = {"mode": "micro", "host": _host_info(), "timings": timings, "parity": parity}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def run_e2e(args) -> dict:
    """Run the real CLI pipeline (`truth.py`, `draw.py`, `draw_coadd.py`, `hsc_psf.py`, `gaia_pair.py`) on 1 tile."""
    from astropy.io import fits
    import block as blk

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.compare) if args.compare else None
    work_dir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="bench_e2e_", dir="/dev/shm"))
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg_full = json.loads(Path(args.block).read_text())
    tile = cfg_full["tiles"][0]
    cfg_1 = blk.part(cfg_full, [tile])
    block_1 = work_dir / "block_1tile.json"
    block_1.write_text(json.dumps(cfg_1))

    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([str(REPO / "src"), str(LEAKAGE_DIR), str(BIAS_DIR), env.get("PYTHONPATH", "")])
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("JAX_PLATFORMS", "cpu")
    if args.swarp:
        env["SWARP"] = args.swarp

    timings: dict[str, dict] = {}
    parity: dict[str, dict] = {}

    def run_cmd(label: str, cmd: list[str]):
        t0 = time.perf_counter()
        milestones: list[dict] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            dt = round(time.perf_counter() - t0, 3)
            s = line.rstrip()
            if s:
                print(f"[{label} +{dt:.2f}s] {s}", flush=True)
                milestones.append({"t_s": dt, "line": s})
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        wall = time.perf_counter() - t0
        timings[label] = {
            "wall_s": round(wall, 3),
            "user_s": round(rusage.ru_utime, 3),
            "sys_s": round(rusage.ru_stime, 3),
            "cpu_s": round(rusage.ru_utime + rusage.ru_stime, 3),
            "max_rss_mb": round(rusage.ru_maxrss / 1024.0, 1),
            "milestones": milestones,
        }

    truth_path = work_dir / "000.npz"
    run_cmd("truth", [sys.executable, "-W", "ignore", str(LEAKAGE_DIR / "truth.py"), str(block_1), str(truth_path), "--shears", "--bulge-disk"])

    draw_out = work_dir / "draw"
    run_cmd(
        "draw_r",
        [
            sys.executable, "-W", "ignore", str(LEAKAGE_DIR / "draw.py"),
            str(block_1), str(truth_path), args.prior, str(draw_out),
            "--delivered", args.rays, "-j", str(args.jobs),
        ],
    )

    if args.real and args.catalogue:
        run_cmd(
            "draw_coadd_ugiz",
            [
                sys.executable, "-W", "ignore", str(LEAKAGE_DIR / "draw_coadd.py"),
                str(block_1), str(truth_path), str(draw_out),
                "--bands", "u", "g", "i", "z",
                "--donor", args.donor, "--real", args.real, "--catalogue", args.catalogue,
                "-j", str(args.jobs),
            ],
        )
        t_hsc0 = time.perf_counter()
        hsc_max_rss = 0.0
        hsc_cpu = 0.0
        z_files = sorted(draw_out.glob("*/bands/WISHES.*.z.fits"))
        hsc_script = BIAS_DIR / "hsc_psf.py"
        if z_files and "--in-place" in hsc_script.read_text():
            cmd_h = [
                sys.executable, "-W", "ignore", str(hsc_script),
                "--in-place", str(Path(args.real) / f"WISHES.{args.donor}.z.fits"),
                *(str(zf) for zf in z_files),
            ]
            p_h = subprocess.Popen(cmd_h, env=env)
            _, st_h, ru_h = os.wait4(p_h.pid, 0)
            rc_h = os.waitstatus_to_exitcode(st_h)
            if rc_h != 0:
                raise subprocess.CalledProcessError(rc_h, cmd_h)
            hsc_cpu = ru_h.ru_utime + ru_h.ru_stime
            hsc_max_rss = ru_h.ru_maxrss / 1024.0
        else:
            for zf in z_files:
                cmd_h = [
                    sys.executable, "-W", "ignore", str(hsc_script),
                    str(zf), str(Path(args.real) / f"WISHES.{args.donor}.z.fits"), str(zf) + ".psf",
                ]
                p_h = subprocess.Popen(cmd_h, env=env)
                _, st_h, ru_h = os.wait4(p_h.pid, 0)
                rc_h = os.waitstatus_to_exitcode(st_h)
                if rc_h != 0:
                    raise subprocess.CalledProcessError(rc_h, cmd_h)
                os.replace(str(zf) + ".psf", zf)
                hsc_cpu += ru_h.ru_utime + ru_h.ru_stime
                hsc_max_rss = max(hsc_max_rss, ru_h.ru_maxrss / 1024.0)
        timings["hsc_psf_4arms"] = {
            "wall_s": round(time.perf_counter() - t_hsc0, 3),
            "cpu_s": round(hsc_cpu, 3),
            "max_rss_mb": round(hsc_max_rss, 1),
        }

    gaia_out = work_dir / "gaia"
    gaia_out.mkdir(exist_ok=True)
    run_cmd("gaia_pair", [sys.executable, "-W", "ignore", str(CALIB_DIR / "gaia_pair.py"), str(truth_path), str(gaia_out)])

    # Save compact golden snapshots for pixel parity across commits
    tile_dash = tile.replace(".", "-")
    exp0 = sorted(cfg_1["rms"])[0]
    snap = out_dir / "snapshots"
    snap.mkdir(exist_ok=True)
    # 1) Full chip 1 of exposure 0 (both no-rays and rays) + full r coadd (1p2z) + u,g,i,z coadd (1p2z)
    with fits.open(draw_out / f"1p2z-rays/images/SP_exp/simu_image-{exp0}.fits") as f:
        np.save(snap / "exp0_ccd1_1p2z_rays.npy", f[2].data)
    with fits.open(draw_out / f"1p2z/images/SP_exp/simu_image-{exp0}.fits") as f:
        np.save(snap / "exp0_ccd1_1p2z.npy", f[2].data)
    with fits.open(draw_out / f"1p2z/images/SP_tiles/CFIS_simu_image-{tile_dash}.fits") as f:
        np.save(snap / "coadd_r_1p2z_center.npy", f[0].data[3000:5000, 3000:5000])
    if args.real and args.catalogue:
        for b, pat, hdu_i in (
            ("u", f"CFIS.{tile}.u.fits", 0),
            ("g", f"calexp-CFIS_{tile.replace('.', '_')}.fits", 1),
            ("i", f"PSS.DR4gold.{tile}.i.fits", 0),
            ("z", f"WISHES.{tile}.z.fits", 1),
        ):
            p = draw_out / "1p2z" / "bands" / pat
            if p.exists():
                with fits.open(p) as f:
                    np.save(snap / f"coadd_{b}_1p2z_center.npy", f[hdu_i].data[3000:5000, 3000:5000])

    if ref_dir and (ref_dir / "snapshots").exists():
        rms0 = cfg_1["rms"][exp0][1] / blk.FAINT_LIGHT
        for sf in sorted((ref_dir / "snapshots").glob("*.npy")):
            if (snap / sf.name).exists():
                ref_a = np.load(sf)
                cur_a = np.load(snap / sf.name)
                est_rms = rms0 if "exp0" in sf.name else float(np.median(np.abs(ref_a - np.median(ref_a))) * 1.4826)
                parity[sf.name] = _compare_arrays(ref_a, cur_a, rms=est_rms)

    if not args.keep_work:
        shutil.rmtree(work_dir)

    total_wall = round(sum(v["wall_s"] for v in timings.values()), 3)
    total_cpu = round(sum(v["cpu_s"] for v in timings.values()), 3)
    summary = {
        "mode": "e2e",
        "jobs": args.jobs,
        "tile": tile,
        "n_exposures": len(cfg_1["rms"]),
        "host": _host_info(),
        "total_wall_s": total_wall,
        "total_cpu_s": total_cpu,
        "timings": timings,
        "parity": parity,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("micro", "e2e"), required=True)
    p.add_argument("--block", required=True)
    p.add_argument("--prior", required=True)
    p.add_argument("--rays", required=True)
    p.add_argument("--donor", default="254.289")
    p.add_argument("--real", default="")
    p.add_argument("--catalogue", default="")
    p.add_argument("--swarp", default="/softs/astromatic/bin/swarp")
    p.add_argument("-j", "--jobs", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--compare", default="")
    p.add_argument("--workdir", default="")
    p.add_argument("--keep-work", action="store_true")
    args = p.parse_args()
    if args.mode == "micro":
        run_micro(args)
    else:
        run_e2e(args)


if __name__ == "__main__":
    main()
