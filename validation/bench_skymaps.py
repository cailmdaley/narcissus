"""Benchmark `narcissus.survey.skymaps` against decasu, HealSparse and dustmaps on the same inputs.

Problems (Legacy Surveys DR9 BASS r band, 66,741 CCDs passing `ccd_cuts`):

- `patch`: the 990 CCDs touching the densest nside-8 HEALPix pixel, mapped
  at nside 32768 by both codes over everything they cover (69 deg^2); pixel-by-pixel accuracy of exposure
  count, total exposure time, 10-sigma 2-arcsec aperture depth and
  inverse-variance-weighted, minimum and maximum seeing.
- `full`: the whole band at nside 4096. decasu assigns each nside-4096 pixel
  to the CCDs containing its centre (rendering at 32768 and degrading costs
  about the patch time per nside-8 region, too long to run); narcissus
  renders at 32768, accumulates coverage fractions at 4096, and streams
  nside-8 regions as decasu does (`ccd_coverage_by_region`).
- `randoms`: 10^7 uniform randoms in a HealSparse footprint (narcissus
  `uniform_randoms` against `healsparse.make_uniform_randoms_fast`).
- `dust`: an nside-1024 SFD map (narcissus `pixel_average(sfd_ebv)` with 2x2
  sub-pixels against dustmaps `SFDQuery` evaluated at the same sub-pixel centres).

Each measurement runs in a fresh process under a wrapper that reads its peak
resident memory, so wall time and memory are clean. Rows go to `validation/results/landscape/survey-maps.json`.

Stages can be run separately and merge into `validation/results/skymaps_bench.json`:
Run: sbatch --account=<account> --cpus-per-task=8 --mem=64G --time=03:00:00 \
       validation/slurm/run.sh python validation/bench_skymaps.py [patch] [full] [randoms] [dust]
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path("/scratch/cdaley/narcissus-campaign/survey-maps/data")
WORK = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / "bench_skymaps"
TABLE = DATA / "ls" / "ccds-annotated-90prime-dr9.fits.gz"
BAND = "r"
APERTURE, NSIG, PIXSCALE = 2.0, 10.0, 0.454
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
HARDWARE = f"Narval {platform.node()} AMD EPYC 7532, {NCPU} cores"
MAPS = ("nexp_sum", "exptime_sum", "maglim_wmean", "fwhm_wmean", "fwhm_min", "fwhm_max")


def load():
    from narcissus.survey.surveys.legacy_surveys import read_legacy_ccds

    return read_legacy_ccds(str(TABLE), band=BAND)


def patch_rows(ra, dec):
    """CCDs touching the nside-8 pixel with the most CCDs, and that pixel."""
    import hpgeom as hpg

    pix = hpg.angle_to_pixel(8, ra.mean(1), dec.mean(1), nest=True)
    target = np.bincount(pix).argmax()
    near = np.zeros(ra.shape[0], dtype=bool)
    for k in range(4):
        near |= hpg.angle_to_pixel(8, ra[:, k], dec[:, k], nest=True) == target
    return np.flatnonzero(near), int(target)


def write_decasu_input(cols, ra, dec, rows, path):
    import fitsio

    n = rows.size
    out = np.zeros(n, dtype=[("expnum", "i8"), ("ccdnum", "i4"), ("band", "U1"), ("mjd_obs", "f8"),
                             ("skyvar", "f8"), ("mag_zero", "f8"), ("fwhm", "f8"), ("exptime", "f8"),
                             *[(f"ra{i}", "f8") for i in range(4)], *[(f"dec{i}", "f8") for i in range(4)]])
    out["expnum"] = cols["exp_id"][rows]
    out["ccdnum"] = cols["ccd_id"][rows]
    out["band"] = BAND
    out["mjd_obs"] = cols["mjd"][rows]
    out["skyvar"] = cols["noise_var"][rows]
    out["mag_zero"] = cols["zeropoint"][rows]
    out["fwhm"] = cols["psf_fwhm"][rows]
    out["exptime"] = cols["exptime"][rows]
    for i in range(4):
        out[f"ra{i}"] = ra[rows, i]
        out[f"dec{i}"] = dec[rows, i]
    fitsio.write(str(path), out, clobber=True)


DECASU_CONFIG = f"""outbase: bench
nside: {{nside}}
nside_coverage: 32
nside_run: 8
use_wcs: false
use_two_amps: false
bad_amps: {{}}
ra_corner_fields: [ra0, ra1, ra2, ra3]
dec_corner_fields: [dec0, dec1, dec2, dec3]
arcsec_per_pix: {PIXSCALE}
maglim_aperture: {APERTURE}
maglim_nsig: {NSIG}
zp_global: 22.5
magzp_field: mag_zero
skyvar_field: skyvar
fwhm_field: fwhm
latitude: 31.9599
longitude: -111.5997
elevation: 2096.0
map_types:
  nexp: [sum]
  exptime: [sum]
  maglim: [wmean]
  fwhm: [wmean, min, max]
"""


_WRAP = (
    "import resource, subprocess, sys; p = subprocess.run(sys.argv[1:]); "
    "print('MAXRSS_KB', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, file=sys.stderr); "
    "sys.exit(p.returncode)"
)


def timed(cmd):
    """Run `cmd` in a fresh wrapper process; return (wall s, peak RSS of the largest process in MB, stdout).

    The peak is that of the single largest process in the tree (for decasu, its
    parent or one forked worker), not the sum over concurrent workers.
    """
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", _WRAP, *cmd], capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{cmd} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    rss = int(re.search(r"MAXRSS_KB (\d+)", p.stderr).group(1)) / 1024
    return wall, rss, p.stdout


def run_decasu(fits_path, outdir, *, nside, pixels=None):
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = outdir / "config.yaml"
    cfg.write_text(DECASU_CONFIG.replace("{nside}", str(nside)))
    cmd = [sys.executable, "-c", "from decasu.decasu_hpix_mapper import main; main()",
           "-c", str(cfg), "-i", str(fits_path), "-b", BAND, "-n", str(NCPU), "-o", str(outdir)]
    if pixels is not None:
        cmd += ["-p", ",".join(str(p) for p in pixels)]
    return timed(cmd)


# --- narcissus worker (runs in its own process) -------------------------------------------

def narcissus_worker(problem, nside, nside_render, out):
    """Map `problem` with narcissus; the whole band streams nside-8 regions with `ccd_coverage_by_region`."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.survey import skymaps

    cols, ra, dec = load()
    rows = patch_rows(ra, dec)[0] if problem == "patch" else np.arange(ra.shape[0])
    sub = {k: v[rows] for k, v in cols.items()}
    pixel_ivar = 10.0 ** (0.8 * (sub["zeropoint"] - 22.5)) / sub["noise_var"]
    # decasu's aperture depth uses its configured plate scale, not the per-CCD one.
    ap = skymaps.flux_ivar(sub["zeropoint"], sub["noise_var"], pixel_scale=PIXSCALE, aperture_diameter=APERTURE)

    def maps_of(cov):
        m = {
            "nexp_sum": skymaps.coverage_sum(cov, np.ones(rows.size)),
            "exptime_sum": skymaps.coverage_sum(cov, sub["exptime"]),
            "maglim_wmean": skymaps.depth_mag(skymaps.coverage_sum(cov, ap), nsigma=NSIG),
            "fwhm_wmean": skymaps.coverage_mean(cov, sub["psf_fwhm"], weights=pixel_ivar),
            "fwhm_min": skymaps.coverage_min(cov, sub["psf_fwhm"]),
            "fwhm_max": skymaps.coverage_max(cov, sub["psf_fwhm"]),
        }
        return {"pixels": cov.pixels, "fracarea": cov.fracarea, **{k: np.asarray(v) for k, v in m.items()}}

    t0 = time.perf_counter()
    if problem == "patch":
        covs = [skymaps.ccd_coverage(ra[rows], dec[rows], nside=nside, nside_render=nside_render)]
    else:
        covs = skymaps.ccd_coverage_by_region(ra, dec, nside=nside, nside_render=nside_render, nside_region=8)
    # Like decasu, write each region's maps to disk as it is finished.
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n, k_max, k_tot, p_tot = 0, 0, 0, 0
    for cov in covs:
        k_max, k_tot, p_tot = max(k_max, cov.row.size), k_tot + cov.row.size, p_tot + cov.pixels.size
        np.savez(out / f"region_{n:04d}.npz", **maps_of(cov))
        n += 1
    t_all = time.perf_counter() - t0
    print(json.dumps({"total_s": t_all, "regions": n, "K_total": int(k_tot), "K_largest_region": int(k_max),
                      "P": int(p_tot)}))


def run_narcissus(problem, nside, nside_render, out):
    return timed([sys.executable, __file__, "narcissus", problem, str(nside), str(nside_render), str(out)])


# --- comparisons ---------------------------------------------------------------------------

def read_decasu(outdir, name, nside_out=None):
    import healsparse

    m = healsparse.HealSparseMap.read(str(outdir / f"bench_{BAND}_{name}.hsp"))
    if nside_out is not None:
        m = m.degrade(nside_out, reduction="mean")
    pix = m.valid_pixels
    return pix, m[pix]


def compare(ours_dir, outdir, nside_out=None):
    parts = [np.load(f) for f in sorted(Path(ours_dir).glob("region_*.npz"))]
    o = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    res = {}
    for name in MAPS:
        pix, ref = read_decasu(outdir, name, nside_out)
        common, i_o, i_r = np.intersect1d(o["pixels"], pix, return_indices=True)
        d = o[name][i_o] - ref[i_r]
        full = o["fracarea"][i_o] == 1.0
        res[name] = {
            "n_ours": int(o["pixels"].size), "n_decasu": int(pix.size), "n_common": int(common.size),
            "max_abs": float(np.max(np.abs(d))),
            "p99_abs": float(np.percentile(np.abs(d), 99)),
            "max_abs_fully_covered": float(np.max(np.abs(d[full]))) if full.any() else None,
            "frac_exact_1e-6": float(np.mean(np.abs(d) < 1e-6)),
        }
    return res


def row(code, version, problem, metric, value, units, command, note=""):
    return {"stage": "survey-property maps", "code": code, "version": version, "problem": problem,
            "metric": metric, "value": value, "units": units, "hardware": HARDWARE, "command": command, "note": note}


def bench_randoms():
    import healsparse
    import hpgeom as hpg
    import jax

    from narcissus.survey import skymaps

    nside = 4096
    pixels = np.sort(hpg.query_box(nside, 150.0, 190.0, 30.0, 60.0, nest=True))
    m = healsparse.HealSparseMap.make_empty(32, nside, dtype=np.bool_, bit_packed=True)
    m[pixels] = True
    area = pixels.size * hpg.nside_to_pixel_area(nside, degrees=True)
    n = 10_000_000
    density = n / area
    rng = np.random.RandomState(0)
    healsparse.make_uniform_randoms_fast(m, 1000, rng=rng)
    skymaps.uniform_randoms(pixels, nside=nside, density=1000 / area, key=jax.random.key(0))
    t0 = time.perf_counter()
    ra_h, dec_h = healsparse.make_uniform_randoms_fast(m, n, rng=rng)
    t_h = time.perf_counter() - t0
    t0 = time.perf_counter()
    ra_n, dec_n = skymaps.uniform_randoms(pixels, nside=nside, density=density, key=jax.random.key(1))
    t_n = time.perf_counter() - t0
    t0 = time.perf_counter()
    ra_s, dec_s = healsparse.make_uniform_randoms(m, n // 10, rng=rng)
    t_s = 10 * (time.perf_counter() - t0)
    # Uniformity at the pixel scale: fraction of points in each of the 4 NEST children.
    child = lambda a, d: np.bincount(hpg.angle_to_pixel(2 * nside, a, d, nest=True) & 3, minlength=4) / a.size  # noqa: E731
    return {"area_deg2": area, "n": n, "narcissus_s": t_n, "healsparse_fast_s": t_h, "healsparse_exact_s_extrapolated": t_s,
            "narcissus_children": child(ra_n, dec_n).tolist(), "healsparse_fast_children": child(ra_h, dec_h).tolist(),
            "narcissus_n": int(ra_n.size)}


def bench_dust():
    import hpgeom as hpg
    from astropy.coordinates import SkyCoord
    from dustmaps.sfd import SFDQuery

    from narcissus.survey import skymaps

    ngp, sgp = str(DATA / "dust" / "SFD_dust_4096_ngp.fits"), str(DATA / "dust" / "SFD_dust_4096_sgp.fits")
    nside = 1024
    t0 = time.perf_counter()
    ours = skymaps.pixel_average(lambda a, d: skymaps.sfd_ebv(a, d, ngp=ngp, sgp=sgp), nside, oversample=2)
    t_n = time.perf_counter() - t0
    t0 = time.perf_counter()
    q = SFDQuery(map_dir=str(DATA / "dust"))
    sub = (hpg.ring_to_nest(nside, np.arange(12 * nside**2))[:, None] * 4 + np.arange(4)).ravel()
    a, d = hpg.pixel_to_angle(2 * nside, sub, nest=True)
    ref = q(SkyCoord(a, d, unit="deg")).reshape(-1, 4).mean(1)
    t_d = time.perf_counter() - t0
    return {"narcissus_s": t_n, "dustmaps_s": t_d, "max_abs_diff": float(np.max(np.abs(ours - ref)))}


def stage_patch(cols, ra, dec):
    rows, target = patch_rows(ra, dec)
    write_decasu_input(cols, ra, dec, rows, WORK / "patch.fits")
    wall_d, rss_d, _ = run_decasu(WORK / "patch.fits", WORK / "decasu_patch", nside=32768, pixels=[target])
    wall_n, rss_n, log = run_narcissus("patch", 32768, 32768, WORK / "narc_patch")
    return {"n_ccd": int(rows.size), "nside8_pixel": target, "decasu_wall_s": wall_d, "decasu_rss_mb": rss_d,
            "narcissus_wall_s": wall_n, "narcissus_rss_mb": rss_n,
            "narcissus_log": json.loads(log.strip().splitlines()[-1]),
            "accuracy": compare(WORK / "narc_patch", WORK / "decasu_patch")}


def stage_full(cols, ra, dec):
    """Whole band at nside 4096: decasu with pixel-centre membership at 4096, narcissus with fractional coverage."""
    write_decasu_input(cols, ra, dec, np.arange(ra.shape[0]), WORK / "full.fits")
    wall_d, rss_d, _ = run_decasu(WORK / "full.fits", WORK / "decasu_full", nside=4096)
    wall_n, rss_n, log = run_narcissus("full", 4096, 32768, WORK / "narc_full")
    import hpgeom as hpg

    n_regions = np.unique(hpg.angle_to_pixel(8, ra.mean(1), dec.mean(1), nest=True)).size
    return {"n_ccd": int(ra.shape[0]), "n_nside8_regions": int(n_regions), "decasu_nside": 4096,
            "decasu_wall_s": wall_d, "decasu_rss_mb": rss_d,
            "narcissus_wall_s": wall_n, "narcissus_rss_mb": rss_n,
            "narcissus_log": json.loads(log.strip().splitlines()[-1]),
            "accuracy": compare(WORK / "narc_full", WORK / "decasu_full")}


STAGES = {"patch": stage_patch, "full": stage_full}


def landscape_rows(summary):
    cmd = "sbatch --cpus-per-task=8 --mem=64G validation/slurm/run.sh python validation/bench_skymaps.py"
    out = []
    p, f = summary["patch"], summary["full"]
    problems = (
        (p, f"{p['n_ccd']} BASS r CCDs touching one nside-8 pixel, maps at nside 32768 over all "
            f"{p['accuracy']['nexp_sum']['n_common']} pixels they cover"),
        (f, f"{f['n_ccd']} BASS r CCDs, maps at nside 4096 (decasu: pixel-centre membership at 4096; "
            "narcissus: coverage fractions rendered at 32768)"),
    )
    for s, problem in problems:
        out += [row("decasu", summary["decasu_version"], problem, "wall time", s["decasu_wall_s"], "s", cmd,
                    f"{NCPU} worker processes"),
                row("decasu", summary["decasu_version"], problem, "peak memory", s["decasu_rss_mb"], "MB", cmd,
                    "largest single process"),
                row("narcissus.survey.skymaps", "survey-maps", problem, "wall time", s["narcissus_wall_s"], "s", cmd,
                    "single process"),
                row("narcissus.survey.skymaps", "survey-maps", problem, "peak memory", s["narcissus_rss_mb"], "MB", cmd, "")]
    for name in MAPS:
        a = p["accuracy"][name]
        out.append(row("narcissus.survey.skymaps vs decasu", "survey-maps", "patch, nside 32768", f"max |diff| {name}",
                       a["max_abs"], "map units", cmd, f"{a['n_common']} common pixels"))
    r = summary["randoms"]
    prob = f"1e7 uniform randoms in a {r['area_deg2']:.0f} deg2 nside-4096 footprint"
    out += [row("narcissus.survey.skymaps", "survey-maps", prob, "wall time", r["narcissus_s"], "s", cmd, "exact equal-area in-pixel sampling"),
            row("healsparse", summary["healsparse_version"], prob, "wall time", r["healsparse_fast_s"], "s", cmd, "make_uniform_randoms_fast"),
            row("healsparse", summary["healsparse_version"], prob, "wall time", r["healsparse_exact_s_extrapolated"], "s", cmd,
                "make_uniform_randoms, timed on 1e6 and scaled by 10")]
    d = summary["dust"]
    prob = "full-sky SFD E(B-V) at nside 1024, mean of 2x2 sub-pixels"
    out += [row("narcissus.survey.skymaps", "survey-maps", prob, "wall time", d["narcissus_s"], "s", cmd, ""),
            row("dustmaps", "1.0.14", prob, "wall time", d["dustmaps_s"], "s", cmd,
                f"same sub-pixel centres; max |diff| {d['max_abs_diff']:.1e} mag")]
    return out


def main(stages):
    import decasu
    import healsparse

    WORK.mkdir(parents=True, exist_ok=True)
    path = Path("validation/results/skymaps_bench.json")
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary["decasu_version"] = decasu.__version__
    summary["healsparse_version"] = healsparse.__version__
    summary["hardware"] = HARDWARE
    cols, ra, dec = load()
    for stage in stages:
        if stage in STAGES:
            summary[stage] = STAGES[stage](cols, ra, dec)
        elif stage == "randoms":
            summary["randoms"] = bench_randoms()
        elif stage == "dust":
            summary["dust"] = bench_dust()
        path.write_text(json.dumps(summary, indent=1))
        print(stage, json.dumps(summary[stage], indent=1), flush=True)
    if all(k in summary for k in ("patch", "full", "randoms", "dust")):
        Path("validation/results/landscape").mkdir(parents=True, exist_ok=True)
        Path("validation/results/landscape/survey-maps.json").write_text(json.dumps(landscape_rows(summary), indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "narcissus":
        narcissus_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        main(sys.argv[1:] or ["patch", "full", "randoms", "dust"])
