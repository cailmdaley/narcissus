"""Wall time and peak memory of clustered galaxy sampling: narcissus against GLASS.

One run samples `--shells` lognormal HEALPix shells at `--nside` into a catalogue of
`--ngal-total` galaxies (positions and true redshifts) and prints one JSON line with
the steady-state wall time (best of `--repeat` after a warm-up) and the process's peak
resident memory. The shells are one band-limited Gaussian overdensity map (`float32`,
band limit `2 nside`, rms 0.25) reused for every shell, so the field generation is not
timed; `narcissus-exact` also receives its harmonic coefficients.

    python validation/bench_galaxies.py --code narcissus --nside 2048 --ngal-total 1e8 --nthreads 32
    python validation/bench_galaxies.py --code narcissus-exact ...
    python validation/bench_galaxies.py --code glass ...

FLASK and CoLoRe are compiled programs that generate their own fields: `--code flask`
writes a FLASK run (lognormal galaxy fields in `--shells` tophat redshift bins with
narcissus shell spectra, Poisson catalogue of `ra, dec, z`), `--code colore` a CoLoRe
run (lognormal 3D box, `--colore-ngrid` cells per side, same `n(z)` and bias), both in
`$GALAXIES_BENCH_DIR`; they run as child processes (peak memory from `getrusage`) with the binaries named by
`$FLASK_BIN` and `$COLORE_BIN`, and each output line is timestamped so the stages
(field generation, sampling, writing) can be separated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import subprocess
import time
from pathlib import Path

import numpy as np


def delta_map(nside: int, lmax: int, nthreads: int, seed: int = 0):
    import ducc0

    ell = np.arange(lmax + 1)
    cl = (1.0 + ell / 100.0) ** -1.5
    cl[:2] = 0.0
    cl *= 0.25**2 / np.sum((2 * ell + 1) / (4 * math.pi) * cl)
    nalm = (lmax + 1) * (lmax + 2) // 2
    rng = np.random.default_rng(seed)
    l_idx = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
    alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)) * np.sqrt(cl[l_idx] / 2)
    alm[: lmax + 1] = alm[: lmax + 1].real * math.sqrt(2)
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    g = ducc0.sht.synthesis(alm=alm[None], lmax=lmax, spin=0, nthreads=nthreads, **base.sht_info())[0]
    return g.astype(np.float32), alm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", choices=["narcissus", "narcissus-exact", "narcissus-gpu", "glass", "flask", "colore"], required=True)
    p.add_argument("--nside", type=int, required=True)
    p.add_argument("--ngal-total", type=float, required=True)
    p.add_argument("--shells", type=int, default=10)
    p.add_argument("--nthreads", type=int, default=1)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--colore-ngrid", type=int, default=1024)
    a = p.parse_args()
    if a.code in ("flask", "colore"):
        return run_external(a)

    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.galaxies import clustering

    lmax = 2 * a.nside
    delta, alm = delta_map(a.nside, lmax, a.nthreads)
    deltas = np.broadcast_to(delta, (a.shells, delta.size))
    zb = np.linspace(0.0, 1.5, a.shells + 2)
    shells = theory.linear_windows(zb)
    z = np.linspace(0.0, 1.5, 600)
    nz = np.exp(-0.5 * ((z - 0.7) / 0.3) ** 2)
    ngal = a.ngal_total / clustering.ARCMIN2_SPHERE
    nbar_s = np.asarray(clustering._shell_densities(shells, z, nz, ngal))
    alms = np.broadcast_to(alm, (a.shells, alm.size)) if a.code == "narcissus-exact" else None
    device = jax.devices("gpu")[0] if a.code == "narcissus-gpu" else None

    def run(key):
        if a.code.startswith("narcissus"):
            cat = clustering.sample_galaxies(deltas, shells, z, nz, ngal, jax.random.key(key), bias=1.5,
                                           delta_alm=alms, nthreads=a.nthreads, device=device)
            return cat.size
        import glass

        rng = np.random.default_rng(key)
        parts = []
        for s, sh in enumerate(shells):
            gw = glass.RadialWindow(np.asarray(sh.za), np.asarray(sh.wa), float(sh.zeff))
            zs, nzs = glass.restrict(z, nz, gw)
            for lon, lat, count in glass.positions_from_delta(float(nbar_s[s]), deltas[s], bias=1.5, rng=rng):
                zz = glass.redshifts_from_nz(int(np.sum(count)), zs, nzs, rng=rng, warn=False)
                parts.append((lon, lat, zz))
        ra, dec, zz = (np.concatenate([p[k] for p in parts]) for k in range(3))
        return ra.size

    import warnings

    warnings.simplefilter("ignore")
    times = []
    for r in range(a.repeat + 1):
        t0 = time.perf_counter()
        n = run(r)
        times.append(time.perf_counter() - t0)
    print(json.dumps({
        "code": a.code, "nside": a.nside, "ngal_total": a.ngal_total, "shells": a.shells, "nthreads": a.nthreads,
        "n_drawn": int(n), "seconds": min(times[1:]), "seconds_first": times[0],
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "input_maps_gb": delta.nbytes / 1024**3,
        "gpu_peak_gb": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1024**3 if a.code == "narcissus-gpu" else None,
    }), flush=True)


def _timestamped_run(cmd, cwd, env):
    """Run `cmd`, returning (output lines with arrival times, wall seconds, child peak RSS in GB, return code)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(["stdbuf", "-oL", "-eL", *cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = [(time.perf_counter() - t0, line.rstrip()) for line in proc.stdout]
    proc.wait()
    wall = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
    return lines, wall, rss, proc.returncode


def run_external(a):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from narcissus.cosmology import theory
    from narcissus.galaxies import clustering

    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    run = Path(os.environ.get("GALAXIES_BENCH_DIR", "/tmp")) / f"{a.code}_{a.nside}_{a.ngal_total:.0e}_{a.shells}_{a.colore_ngrid}"
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.nthreads))
    zmax, bias = 1.5, 1.5
    z = np.linspace(0.0, zmax, 601)
    nz = np.exp(-0.5 * ((z - 0.7) / 0.3) ** 2)
    nz_arcmin2 = a.ngal_total / clustering.ARCMIN2_SPHERE * nz / np.trapezoid(nz, z)  # dN/dz/arcmin^2

    if a.code == "flask":
        zb = np.linspace(0.0, zmax, a.shells + 1)
        lmax = 2 * a.nside
        windows = [theory.RadialWindow(za=jnp.linspace(lo, hi, 64), wa=jnp.ones(64), zeff=0.5 * (lo + hi)) for lo, hi in zip(zb[:-1], zb[1:])]
        cls = np.asarray(theory.shell_cls(cosmo, windows, lmax=lmax), dtype=np.float64) * bias**2
        info = ["# Field number, z bin number, mean, shift, field type, zmin, zmax"]
        ell = np.arange(lmax + 1)
        for i in range(a.shells):
            info.append(f"1 {i + 1} 0.0 1.0 1 {zb[i]:.6f} {zb[i + 1]:.6f}")
            for j in range(i, a.shells):
                np.savetxt(run / f"clinput-f1z{i + 1}f1z{j + 1}.dat", np.column_stack([ell[1:], cls[i, j, 1:]]))
        (run / "info.dat").write_text("\n".join(info) + "\n")
        np.savetxt(run / "zsel-f1.dat", np.column_stack([z, nz_arcmin2]))
        cfg = {
            "DIST": "LOGNORMAL", "RNDSEED": 1, "POISSON": 1, "OMEGA_m": float(cosmo.omega_m), "OMEGA_L": 1 - float(cosmo.omega_m),
            "W_de": -1.0, "ELLIP_SIGMA": -1, "GALDENSITY": 1, "FIELDS_INFO": "info.dat", "CHOL_IN_PREFIX": 0, "CL_PREFIX": "clinput-",
            "ALLOW_MISS_CL": 0, "SCALE_CLS": 1.0, "WINFUNC_SIGMA": -1, "APPLY_PIXWIN": 0, "SUPPRESS_L": -1000, "SUP_INDEX": -6,
            "SELEC_SEPARABLE": 1, "SELEC_PREFIX": 0, "SELEC_Z_PREFIX": "zsel-", "SELEC_SCALE": 1.0, "SELEC_TYPE": 0,
            "STARMASK": 0, "EXTRAP_DIPOLE": 0, "LRANGE": f"1 {lmax}", "CROP_CL": 0, "SHEAR_LMAX": a.nside, "NSIDE": a.nside,
            "USE_HEALPIX_WGTS": 0, "MINDIAG_FRAC": 1e-12, "BADCORR_FRAC": 0, "REGULARIZE_METHOD": 1, "NEW_EVAL": 1e-18,
            "REGULARIZE_STEP": 0.0001, "REG_MAXSTEPS": 1000, "ADD_FRAC": 1e-10, "ZSEARCH_TOL": 0.0001, "EXIT_AT": 0,
            "FITS2TGA": 0, "USE_UNSEEN": 0, "LRANGE_OUT": f"2 {lmax}", "MMAX_OUT": -1, "ANGULAR_COORD": 2, "DENS2KAPPA": 0,
            "CATALOG_OUT": "catalog.fits", "CATALOG_COLS": "ra dec z",
        }
        for out in ("FLIST_OUT", "SMOOTH_CL_PREFIX", "XIOUT_PREFIX", "GXIOUT_PREFIX", "GCLOUT_PREFIX", "COVL_PREFIX",
                    "REG_COVL_PREFIX", "REG_CL_PREFIX", "CHOLESKY_PREFIX", "AUXALM_OUT", "RECOVAUXCLS_OUT", "AUXMAP_OUT",
                    "DENS2KAPPA_STAT", "MAP_OUT", "MAPFITS_PREFIX", "RECOVALM_OUT", "RECOVCLS_OUT", "SHEAR_ALM_PREFIX",
                    "SHEAR_FITS_PREFIX", "SHEAR_MAP_OUT", "MAPWER_OUT", "MAPWERFITS_PREFIX", "ELLIP_MAP_OUT", "ELLIPFITS_PREFIX"):
            cfg[out] = 0
        (run / "flask.config").write_text("".join(f"{k}: {v}\n" for k, v in cfg.items()))
        (run / "catalog.fits").unlink(missing_ok=True)
        lines, wall, rss, code = _timestamped_run([os.environ["FLASK_BIN"], "flask.config"], run, env)
        first = next(i for i, (_, l) in enumerate(lines) if "Poisson sampling" in l)
        written = next((t for t, l in lines if "Catalog written to" in l), wall)
        # each FLASK step prints its line when it finishes, so sampling starts when the line before it ends
        stages = {"fields_s": lines[first - 1][0], "sampling_and_catalogue_s": written - lines[first - 1][0]}
    else:
        k = np.geomspace(1e-4, 30.0, 2000)
        h = float(cosmo.h)
        pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k * h), jnp.asarray(0.0))) * h**3
        np.savetxt(run / "pk.dat", np.column_stack([k, pk]))
        nz_deg2 = nz_arcmin2 * 3600.0
        np.savetxt(run / "nz.txt", np.column_stack([z, nz_deg2]))
        np.savetxt(run / "bz.txt", np.column_stack([z, np.full(z.size, bias)]))
        cfg = f"""global: {{ prefix_out= "out"; output_format= "FITS"; output_density= false; pk_filename= "pk.dat";
  z_min= 0.001; z_max= {zmax}; seed= 1; write_pred= false; pred_dz= 0.1; just_write_pred= false; }}
field_par: {{ r_smooth= 1.0; smooth_potential= true; n_grid= {a.colore_ngrid}; dens_type= 0; lpt_buffer_fraction= 0.6; lpt_interp_type= 1; lpt_vels= 0; output_lpt= 0; }}
cosmo_par: {{ omega_M= {float(cosmo.omega_m)}; omega_L= {1 - float(cosmo.omega_m)}; omega_B= {float(cosmo.omega_b)}; h= {h}; w= -1.0; ns= {float(cosmo.n_s)}; sigma_8= 0.811; }}
srcs1: {{ nz_filename= "nz.txt"; bias_filename= "bz.txt"; include_lensing= false; store_skewers= false; }}
"""
        (run / "colore.cfg").write_text(cfg)
        for f in run.glob("out_*"):
            f.unlink()
        lines, wall, rss, code = _timestamped_run([os.environ["COLORE_BIN"], "colore.cfg"], run, env)
        stages = {"log_tail": [l for _, l in lines if "time" in l.lower()][-12:]}
    n_drawn = None
    for t, l in lines:
        m = re.search(r"(\d+) (?:galaxies|objects|sources)", l)
        if m:
            n_drawn = int(m.group(1))
    print(json.dumps({"code": a.code, "nside": a.nside, "ngal_total": a.ngal_total, "shells": a.shells, "nthreads": a.nthreads,
                      "colore_ngrid": a.colore_ngrid if a.code == "colore" else None, "returncode": code, "seconds": wall,
                      "peak_rss_gb": rss, "stages": stages, "n_drawn_reported": n_drawn,
                      "log_tail": [l for _, l in lines[-25:]]}), flush=True)


if __name__ == "__main__":
    main()
