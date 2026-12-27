"""Fresh-process speed, memory, stage-breakdown, and gradient benchmarks for narcissus vs GLASS.

Each invocation measures one `(code, mode, nside, nthreads)` configuration in a
fresh Python process so kernel `VmHWM` peak RSS is uncontaminated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "validation" / "results"


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _load_or_build_inputs(nside: int, lmax: int, n_shells: int = 5, ncorr: int = 3) -> dict:
    """Load exact CAMB bench inputs at nside=256/1024, or smoothly extend to lmax=4096/8192."""
    import healpy as hp

    exact_path = RESULTS / f"bench_inputs_nside{nside}.npz"
    if exact_path.exists() and n_shells == 5:
        d = np.load(exact_path)
        if d["cls_mat"].shape[-1] >= lmax + 1:
            return {k: d[k] for k in d.files}

    # Extend exact nside=1024 CAMB 5-shell inputs cleanly with a PSD-preserving power law
    base_path = RESULTS / "bench_inputs_nside1024.npz"
    d = np.load(base_path)
    cls_base = d["cls_mat"]  # (5, 5, 2049)
    nl_base = cls_base.shape[-1]
    cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    cls_mat[:, :, :nl_base] = cls_base
    l0 = nl_base - 1
    ell_ext = np.arange(nl_base, lmax + 1, dtype=np.float64)
    scale = (ell_ext / float(l0)) ** (-2.2)
    cls_mat[:, :, nl_base:] = cls_base[:, :, l0 : l0 + 1] * scale[None, None, :]

    pw0, pw2 = hp.pixwin(nside, pol=True, lmax=lmax, datapath=os.environ.get("HEALPY_DATAPATH"))
    pw_ratio = np.where(pw0 > 0, pw2 / pw0, 1.0).astype(np.float64)
    return {
        "cls_mat": cls_mat,
        "z_eff": d["z_eff"].astype(np.float64),
        "w_lens": d["w_lens"].astype(np.float64),
        "chi": d["chi"].astype(np.float64),
        "h_over_h0": d["h_over_h0"].astype(np.float64),
        "omega_m0": float(d["omega_m0"]),
        "ncorr": int(ncorr),
        "pw_ratio": pw_ratio,
    }


def run_glass(nside: int, lmax: int, nruns: int, nthreads: int, skip_solve: bool, backend: str = "numpy") -> dict:
    """GLASS from a seed to the shear map; `backend="jax"` passes JAX arrays and GLASS's JAX generator."""
    import camb
    from cosmology.compat.camb import Cosmology
    import glass

    data = _load_or_build_inputs(nside, lmax)
    pars = camb.set_params(
        H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9
    )
    cosmo = Cosmology(camb.get_background(pars))
    zb = glass.distance_grid(cosmo, 0.0, 1.5, num=6)
    shells = glass.linear_windows(zb)
    fields = glass.lognormal_fields(shells)

    cls_mat = data["cls_mat"]
    n_shells = cls_mat.shape[0]
    ncorr = int(data["ncorr"])
    cls_glass = [
        cls_mat[i, j].copy() if (i - j) <= ncorr else np.array([], dtype=np.float64)
        for i in range(n_shells)
        for j in range(i, -1, -1)
    ]

    if skip_solve:
        gls = cls_glass
        t_solve = None
    else:
        t0 = time.perf_counter()
        gls = glass.solve_gaussian_spectra(fields, cls_glass)
        t_solve = time.perf_counter() - t0

    if backend == "jax":
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import glass.jax

        gls = [jnp.asarray(g) for g in gls]

        def make_rng(seed):
            return glass.jax.Generator(seed=seed)
    else:
        make_rng = np.random.default_rng

    # Warmup 1 realization (loads pixel weights into healpy cache if needed)
    rng_w = make_rng(999)
    mpc = glass.MultiPlaneConvergence(cosmo)
    for delta_i, w in zip(glass.generate(fields, gls, nside, ncorr=ncorr, rng=rng_w), shells, strict=True):
        mpc.add_window(delta_i, w)
    (gamma_w,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
    _ = float(gamma_w.real[0])
    del mpc, gamma_w
    gc.collect()

    times = []
    t_gen_list = []
    t_k2s_list = []
    for r in range(nruns):
        rng = make_rng(1000 + r)
        t_start = time.perf_counter()
        mpc = glass.MultiPlaneConvergence(cosmo)
        for delta_i, w in zip(glass.generate(fields, gls, nside, ncorr=ncorr, rng=rng), shells, strict=True):
            mpc.add_window(delta_i, w)
        t_mid = time.perf_counter()
        (gamma,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
        _ = float(gamma.real[0])
        t_end = time.perf_counter()
        times.append(t_end - t_start)
        t_gen_list.append(t_mid - t_start)
        t_k2s_list.append(t_end - t_mid)
        del mpc, gamma
        gc.collect()

    return {
        "code": "glass",
        "mode": "glass_default" if backend == "numpy" else "glass_jax",
        "glass_version": glass.__version__,
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_solve_s": t_solve,
        "t_compile_s": 0.0,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times)),
        "t_gen_born_mean_s": float(np.mean(t_gen_list)),
        "t_k2s_mean_s": float(np.mean(t_k2s_list)),
        "t_grad_engine_s": None,
        "t_grad_masked_s": None,
        "peak_rss_forward_mb": _peak_rss_mb(),
        "peak_rss_mb": _peak_rss_mb(),
    }


def _born_last_plane_weights(data: dict) -> np.ndarray:
    """Born weights of each shell on the convergence at the last shell plane (GLASS's point weights)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing

    w = lensing.born_weights(data["chi"], data["z_eff"], data["w_lens"], data["chi"], data["h_over_h0"], data["omega_m0"], quadrature=False)
    return np.asarray(w)[-1]


def run_healpy(nside: int, lmax: int, nruns: int, nthreads: int) -> dict:
    """A plain healpy pipeline: `synalm` for correlated shells, `alm2map`, exponentiate, Born sum, shear.

    The shells are correlated with healpy's full Cholesky (`synalm(new=True)`) on the same
    banded spectra the other codes use; the convergence is analysed with pixel weights in one
    pass and turned into shear with `alm2map_spin`, as GLASS does.
    """
    import healpy as hp

    data = _load_or_build_inputs(nside, lmax)
    cls_mat = data["cls_mat"][:, :, : lmax + 1]
    n_shells = cls_mat.shape[0]
    ncorr = int(data["ncorr"])
    cls_list = [
        cls_mat[i, i + d] if d <= ncorr else np.zeros(lmax + 1)
        for d in range(n_shells)
        for i in range(n_shells - d)
    ]
    ell = np.arange(lmax + 1)
    variances = np.array([np.sum((2 * ell + 1) / (4 * np.pi) * cls_mat[i, i]) for i in range(n_shells)])
    w_born = _born_last_plane_weights(data)
    fl = np.zeros(lmax + 1)
    fl[2:] = -np.sqrt((ell[2:] + 2.0) * (ell[2:] - 1.0) / (ell[2:] * (ell[2:] + 1.0)))
    datapath = os.environ.get("HEALPY_DATAPATH")

    def realise(seed):
        np.random.seed(seed)  # synalm draws from NumPy's global generator
        alms = hp.synalm(cls_list, lmax=lmax, new=True)
        kappa = np.zeros(12 * nside * nside)
        for i in range(n_shells):
            if w_born[i] == 0.0:
                continue
            g = hp.alm2map(alms[i], nside, lmax=lmax)
            kappa += w_born[i] * np.expm1(g - 0.5 * variances[i])
        klm = hp.map2alm(kappa, lmax=lmax, use_pixel_weights=True, datapath=datapath)
        elm = hp.almxfl(klm, fl)
        return np.asarray(hp.alm2map_spin([elm, np.zeros_like(elm)], nside, 2, lmax))

    realise(999)
    gc.collect()
    times = []
    for r in range(nruns):
        t0 = time.perf_counter()
        gamma = realise(1000 + r)
        times.append(time.perf_counter() - t0)
        del gamma
        gc.collect()
    return {
        "code": "healpy",
        "mode": "healpy_synalm",
        "healpy_version": hp.__version__,
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_solve_s": None,
        "t_compile_s": 0.0,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times)),
        "peak_rss_forward_mb": _peak_rss_mb(),
        "peak_rss_mb": _peak_rss_mb(),
    }


def _write_flask_inputs(workdir: Path, data: dict, lmax: int) -> list[tuple[float, float]]:
    """Write FLASK's field table and per-pair spectra; return the shells' redshift edges."""
    import camb

    cls_mat = data["cls_mat"][:, :, : lmax + 1]
    n_shells = cls_mat.shape[0]
    pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9)
    bg = camb.get_background(pars)
    # GLASS's linear windows on a comoving-distance grid from z = 0 to 1.5 in five shells.
    chi_edges = np.linspace(0.0, bg.comoving_radial_distance(1.5), n_shells + 1)
    z_edges = np.concatenate([[0.0], bg.redshift_at_comoving_radial_distance(chi_edges[1:])])
    z_edges[0] = 1e-4
    edges = list(zip(z_edges[:-1], z_edges[1:]))
    with open(workdir / "fields.dat", "w") as fh:
        fh.write("# field zbin mean shift type zmin zmax\n")
        for i, (z0, z1) in enumerate(edges):
            fh.write(f"1 {i + 1} 0.0 1.0 1 {z0:.6f} {z1:.6f}\n")
    # FLASK needs a radial selection function for density fields even when it samples no galaxies.
    np.savetxt(workdir / "flaskSel-f1.dat", np.column_stack([np.linspace(0.0, 2.0, 201), np.ones(201)]))
    ell = np.arange(lmax + 1)
    for i in range(n_shells):
        for j in range(i, n_shells):
            np.savetxt(workdir / f"flaskCl-f1z{i + 1}f1z{j + 1}.dat", np.column_stack([ell[1:], cls_mat[i, j, 1:]]))
    return edges


def _flask_config(nside: int, lmax: int, seed: int, chol_in: str, chol_out: str, shear_out: str) -> str:
    keys = {
        "DIST": "LOGNORMAL", "RNDSEED": seed, "POISSON": 0,
        "OMEGA_m": 0.3153, "OMEGA_L": 0.6847, "W_de": -1.0, "ELLIP_SIGMA": -1, "GALDENSITY": 0,
        "FIELDS_INFO": "fields.dat", "CHOL_IN_PREFIX": chol_in, "CL_PREFIX": "flaskCl-", "ALLOW_MISS_CL": 0,
        "SCALE_CLS": 1.0, "WINFUNC_SIGMA": -1, "APPLY_PIXWIN": 0, "SUPPRESS_L": -1000, "SUP_INDEX": -6,
        "SELEC_SEPARABLE": 1, "SELEC_PREFIX": 0, "SELEC_Z_PREFIX": "flaskSel-", "SELEC_SCALE": 1.0, "SELEC_TYPE": 0,
        "STARMASK": 0, "EXTRAP_DIPOLE": 0, "LRANGE": f"2 {lmax}", "CROP_CL": 1, "SHEAR_LMAX": lmax,
        "NSIDE": nside, "USE_HEALPIX_WGTS": 1, "MINDIAG_FRAC": 1e-12, "BADCORR_FRAC": 0,
        "REGULARIZE_METHOD": 1, "NEW_EVAL": 1e-18, "REGULARIZE_STEP": 0.0001, "REG_MAXSTEPS": 1000,
        "ADD_FRAC": 1e-10, "ZSEARCH_TOL": 0.0001, "EXIT_AT": "SHEAR_FITS_PREFIX", "FITS2TGA": 0, "USE_UNSEEN": 0,
        "LRANGE_OUT": f"2 {lmax}", "MMAX_OUT": -1, "ANGULAR_COORD": 2, "DENS2KAPPA": 1, "FLIST_OUT": 0,
        "SMOOTH_CL_PREFIX": 0, "XIOUT_PREFIX": 0, "GXIOUT_PREFIX": 0, "GCLOUT_PREFIX": 0, "COVL_PREFIX": 0,
        "REG_COVL_PREFIX": 0, "REG_CL_PREFIX": 0, "CHOLESKY_PREFIX": chol_out, "AUXALM_OUT": 0,
        "RECOVAUXCLS_OUT": 0, "AUXMAP_OUT": 0, "DENS2KAPPA_STAT": 0, "MAP_OUT": 0, "MAPFITS_PREFIX": 0,
        "RECOVALM_OUT": 0, "RECOVCLS_OUT": 0, "SHEAR_ALM_PREFIX": 0, "SHEAR_FITS_PREFIX": shear_out,
        "SHEAR_MAP_OUT": 0, "MAPWER_OUT": 0, "MAPWERFITS_PREFIX": 0, "ELLIP_MAP_OUT": 0,
        "ELLIPFITS_PREFIX": 0, "CATALOG_OUT": 0, "CATALOG_COLS": "ra dec",
    }
    return "".join(f"{k}: {v}\n" for k, v in keys.items())


def run_flask(nside: int, lmax: int, nruns: int, nthreads: int, flask_bin: str) -> dict:
    """FLASK from a seed to shear maps, in fresh processes as FLASK runs.

    The first run transforms the spectra to Gaussian ones and writes the Cholesky factors;
    the timed runs read them back (`CHOL_IN_PREFIX`), the equivalent of solving the spectra
    once. FLASK integrates convergence for every shell plane and writes kappa and shear FITS
    maps for each to node-local disk (`$SLURM_TMPDIR`), which the timings include.
    """
    import resource
    import shutil
    import subprocess

    data = _load_or_build_inputs(nside, lmax)
    workdir = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / f"flask_{nside}"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    _write_flask_inputs(workdir, data, lmax)
    env = dict(os.environ, OMP_NUM_THREADS=str(nthreads))

    def run(cfg: str) -> tuple[float, str]:
        (workdir / "run.config").write_text(cfg)
        t0 = time.perf_counter()
        res = subprocess.run([flask_bin, "run.config"], cwd=workdir, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(res.stdout[-2000:] + res.stderr[-2000:])
        return dt, res.stdout

    (workdir / "out").mkdir()
    t_first, _ = run(_flask_config(nside, lmax, 1, 0, "flaskchol-", "out/kappa-gamma-"))
    times, logs = [], []
    for r in range(nruns):
        dt, log = run(_flask_config(nside, lmax, 1000 + r, "flaskchol-", 0, "out/kappa-gamma-"))
        times.append(dt)
        logs.append(log)
    peak_children_gib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0**2
    return {
        "code": "flask",
        "mode": "flask_chol_in",
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_first_run_s": t_first,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times)),
        "peak_rss_mb": peak_children_gib * 1024.0,
        "peak_rss_forward_mb": peak_children_gib * 1024.0,
        "log_tail": logs[-1][-3000:],
    }


_COLORE_CFG = """global:
{{
  prefix_out= "{prefix}";
  output_format= "FITS";
  output_density= false;
  pk_filename= "{pk}";
  z_min= 0.001;
  z_max= {zmax};
  seed= {seed};
  write_pred= false;
  just_write_pred= false;
  pred_dz= 0.1;
}}
field_par:
{{
  r_smooth= {r_smooth};
  smooth_potential= true;
  n_grid= {n_grid};
  dens_type= 0;
  lpt_buffer_fraction= 0.6;
  lpt_interp_type= 1;
  output_lpt= 0;
  lpt_vels= 0;
}}
cosmo_par:
{{
  omega_M= {om};
  omega_L= {ol};
  omega_B= {ob};
  h= {h};
  w= -1.0;
  ns= {ns};
  sigma_8= {s8};
}}
kappa:
{{
  z_out= [{zmax}];
  nside= {nside};
}}
"""


def _linear_kappa_cl(z_source: float, lmax: int, sigma_z: float = 0.005):
    """CAMB linear-theory convergence spectrum for sources in a thin Gaussian shell at `z_source`."""
    import camb
    from camb.sources import GaussianSourceWindow

    pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9,
                           lmax=lmax + 100, WantTransfer=True, kmax=50.0)
    pars.NonLinear = camb.model.NonLinear_none
    pars.SourceWindows = [GaussianSourceWindow(redshift=z_source, source_type="lensing", sigma=sigma_z)]
    pars.SourceTerms.limber_windows = True
    res = camb.get_results(pars)
    cl = res.get_source_cls_dict(lmax=lmax, raw_cl=True)["W1xW1"]
    return pars, res, cl


def run_colore(
    nside: int, n_grid: int, nthreads: int, colore_bin: str, r_smooth_cells: float = 0.5, z_max: float = 1.5
) -> dict:
    """CoLoRe from a seed to a convergence map at `z_max`: a 3D lognormal box, then line-of-sight Born integration.

    CoLoRe draws the Gaussian density on an `n_grid^3` Cartesian grid enclosing the
    lightcone to `z_max` (Gaussian-smoothed over `r_smooth_cells` grid cells), exponentiates it, and integrates the
    convergence through the grid for each HEALPix pixel. Its angular resolution is set by
    the grid, so the run also reports the fraction of the linear-theory convergence power
    the map recovers as a function of multipole.
    """
    import resource
    import shutil
    import subprocess

    import healpy as hp

    lmax = 2 * nside
    pars, res, cl_theory = _linear_kappa_cl(z_max, lmax)
    h = pars.H0 / 100.0
    chi_max = res.comoving_radial_distance(z_max) * h  # Mpc/h
    cell = 2.0 * chi_max / n_grid
    workdir = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / f"colore_{n_grid}"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    kh, _, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=30.0, npoints=2000)
    np.savetxt(workdir / "pk.dat", np.column_stack([kh, pk[0]]))
    omega_m = (pars.ombh2 + pars.omch2 + pars.omnuh2) / h**2
    cfg = _COLORE_CFG.format(
        prefix=workdir / "out", pk=workdir / "pk.dat", zmax=z_max, seed=1001, r_smooth=round(r_smooth_cells * cell, 3),
        n_grid=n_grid, om=omega_m, ol=1.0 - omega_m, ob=pars.ombh2 / h**2, h=h, ns=pars.InitPower.ns,
        s8=float(res.get_sigma8_0()), nside=nside,
    )
    (workdir / "param.cfg").write_text(cfg)
    env = dict(os.environ, OMP_NUM_THREADS=str(nthreads))
    t0 = time.perf_counter()
    out = subprocess.run([colore_bin, "param.cfg"], cwd=workdir, env=env, capture_output=True, text=True)
    t_run = time.perf_counter() - t0
    if out.returncode != 0:
        raise RuntimeError(out.stdout[-3000:] + out.stderr[-3000:])
    peak_gib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0**2
    kappa = hp.read_map(str(workdir / "out_kappa_z000.fits"))
    cl_map = hp.anafast(kappa, lmax=lmax, use_pixel_weights=True, datapath=os.environ.get("HEALPY_DATAPATH"))
    pw = hp.pixwin(nside, lmax=lmax, datapath=os.environ.get("HEALPY_DATAPATH"))
    ratio = np.where(cl_theory > 0, cl_map / (cl_theory * pw**2), np.nan)
    ell = np.arange(lmax + 1)
    edges = np.unique(np.round(np.geomspace(10, lmax, 25)).astype(int))
    band = [float(np.nanmean(ratio[a:b])) for a, b in zip(edges[:-1], edges[1:])]
    off = [int(a) for a, r in zip(edges[:-1], band) if not 0.5 <= r <= 2.0]
    return {
        "code": "colore",
        "mode": f"colore_lognormal_grid{n_grid}",
        "nside": nside,
        "lmax": lmax,
        "n_grid": n_grid,
        "cell_mpc_h": cell,
        "r_smooth_mpc_h": r_smooth_cells * cell,
        "chi_max_mpc_h": chi_max,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_realization_mean_s": t_run,
        "t_realization_with_rng_mean_s": t_run,
        "peak_rss_mb": peak_gib * 1024.0,
        "peak_rss_forward_mb": peak_gib * 1024.0,
        "kappa_power_ratio_band_edges": edges.tolist(),
        "kappa_power_ratio_bands": band,
        "ell_power_off_by_2": off[0] if off else None,
        "log_tail": out.stdout[-3000:],
    }


def run_jaxfli(
    nside: int, mesh: int, nthreads: int, nruns: int, nb_shells: int = 10, z_source: float = 1.4, sigma_z: float = 0.05
) -> dict:
    """jax-fli's Gaussian path from a seed to a shear map: Gaussian initial conditions on an
    `mesh^3` grid enclosing the lightcone to z = 1.5, second-order LPT painted onto
    `nb_shells` HEALPix shells, Born convergence for sources in a Gaussian shell at
    `z_source` (width `sigma_z`), and Kaiser-Squires shear (its `ducc0` transforms).

    The whole forward model runs under `jax.jit`; the timing is steady state after one call.
    Like CoLoRe, the angular resolution is set by the mesh, so the run also reports the
    fraction of the linear-theory convergence power recovered as a function of multipole.
    """
    import jax

    jax.config.update("jax_enable_x64", False)
    import healpy as hp
    import jax.numpy as jnp
    import jax_cosmo as jc
    import jax_fli as jfli

    lmax = 2 * nside
    cosmo = jc.Planck18()
    box = tuple(float(b) for b in jfli.compute_box_size_from_redshift(cosmo, 1.5, (0.5, 0.5, 0.5)))
    nz = [jc.redshift.kde_nz(jnp.array([z_source]), jnp.array([1.0]), bw=sigma_z)]
    painting = jfli.PaintingOptions(target="spherical")

    @jax.jit
    def forward(key):
        field = jfli.gaussian_initial_conditions(key, mesh_size=(mesh,) * 3, box_size=box, cosmo=cosmo, nside=nside)
        lightcone, _ = jfli.lpt(cosmo, field, nb_shells=nb_shells, order=2, painting=painting)
        kappa = jfli.born(cosmo, lightcone, nz_shear=nz, max_z=1.5)
        return kappa.array, kappa.get_shear(lmax=lmax, method="ducc0").array

    t0 = time.perf_counter()
    kappa, gamma = forward(jax.random.PRNGKey(0))
    gamma.block_until_ready()
    t_compile = time.perf_counter() - t0
    times = []
    for r in range(nruns):
        t0 = time.perf_counter()
        kappa, gamma = forward(jax.random.PRNGKey(1 + r))
        gamma.block_until_ready()
        times.append(time.perf_counter() - t0)
    peak = _peak_rss_mb()
    _, _, cl_theory = _linear_kappa_cl(z_source, lmax, sigma_z)
    cl_map = hp.anafast(np.asarray(kappa, dtype=np.float64).reshape(-1, 12 * nside * nside)[0], lmax=lmax, iter=3)
    pw = hp.pixwin(nside, lmax=lmax, datapath=os.environ.get("HEALPY_DATAPATH"))
    ratio = np.where(cl_theory > 0, cl_map / (cl_theory * pw**2), np.nan)
    edges = np.unique(np.round(np.geomspace(10, lmax, 25)).astype(int))
    band = [float(np.nanmean(ratio[a:b])) for a, b in zip(edges[:-1], edges[1:])]
    off = [int(a) for a, r in zip(edges[:-1], band) if not 0.5 <= r <= 2.0]
    return {
        "code": "jax_fli",
        "mode": f"jaxfli_2lpt_mesh{mesh}",
        "nside": nside,
        "lmax": lmax,
        "mesh": mesh,
        "nb_shells": nb_shells,
        "box_mpc_h": box,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_compile_s": t_compile,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times)),
        "peak_rss_mb": peak,
        "peak_rss_forward_mb": peak,
        "kappa_power_ratio_band_edges": edges.tolist(),
        "kappa_power_ratio_bands": band,
        "ell_power_off_by_2": off[0] if off else None,
    }


def run_narcissus(
    mode: str,
    nside: int,
    lmax: int,
    nruns: int,
    nthreads: int,
    skip_solve: bool,
    run_grad: bool,
    run_stages: bool,
    latents: str = "white_noise",
    sht_backend: str = "ducc0",
) -> dict:
    import ducc0
    import healpy as hp
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from narcissus.fields import lensing, lognormal, sht

    data = _load_or_build_inputs(nside, lmax)
    cls_mat = jnp.asarray(data["cls_mat"], dtype=jnp.float64)
    z_eff = jnp.asarray(data["z_eff"], dtype=jnp.float64)
    w_lens = jnp.asarray(data["w_lens"], dtype=jnp.float64)
    chi = jnp.asarray(data["chi"], dtype=jnp.float64)
    h_over_h0 = jnp.asarray(data["h_over_h0"], dtype=jnp.float64)
    omega_m0 = float(data["omega_m0"])
    ncorr = int(data["ncorr"])
    pw_ratio = jnp.asarray(data["pw_ratio"], dtype=jnp.float64)
    n_shells = cls_mat.shape[0]
    n_real = 2 * sht.nalm(lmax) - lmax - 1

    use_f32 = mode.endswith("_f32")
    rdtype = jnp.float32 if use_f32 else jnp.float64
    base_mode = mode[:-4]  # strip _f64 / _f32

    if skip_solve:
        gls = cls_mat
        t_solve = None
    else:
        t0 = time.perf_counter()
        gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
        gls.block_until_ready()
        t_solve = time.perf_counter() - t0

    diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
    variances = lognormal.cl2var(diag_gls)

    # Preload pixel weights once outside JIT if needed (matches steady-state production)
    w_pix = jnp.asarray(sht.load_pixel_weights(nside), dtype=rdtype) if base_mode.startswith("hpx_pix") else None
    pw_use = pw_ratio.astype(rdtype)
    last_plane = jnp.eye(n_shells)[-1]

    def _build_forward():
        if base_mode == "hpx_unif3":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappa = lensing.born_lensing(
                    deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
                ).kappa_sources
                gamma = lensing.kappa_to_shear(
                    kappa, lmax=lmax, niter=3, weights="uniform", pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "hpx_pix1":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappa = lensing.born_lensing(
                    deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
                ).kappa_sources
                gamma = lensing.kappa_to_shear(
                    kappa, lmax=lmax, niter=1, weights=w_pix, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "hpx_pix0":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappa = lensing.born_lensing(
                    deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
                ).kappa_sources
                gamma = lensing.kappa_to_shear(
                    kappa, lmax=lmax, niter=0, weights=w_pix, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode in ("gl_to_hpx", "gl125_to_hpx"):
            oversample = 1.25 if base_mode == "gl125_to_hpx" else 1.0
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, lmax=lmax, grid="GL", gl_oversample=oversample, nthreads=nthreads,
                    sht_backend=sht_backend,
                )
                kappa = lensing.born_lensing(
                    deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
                ).kappa_sources
                gamma = lensing.kappa_to_shear(
                    kappa, lmax=lmax, nside=nside, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "gl_to_hpx_allplanes":
            # Shear at every shell plane, the output FLASK produces.
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, lmax=lmax, grid="GL", nthreads=nthreads, sht_backend=sht_backend
                )
                kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False).kappa_shells
                return jnp.stack([
                    lensing.kappa_to_shear(k, lmax=lmax, nside=nside, pixwin_ratio=pw_use, nthreads=nthreads)
                    for k in kappas
                ])
            return fwd, "hpx_map"

        if base_mode in ("stream_to_hpx", "stream_to_alm"):
            # Draws, correlates, exponentiates and Born-sums one shell at a time from a key.
            def fwd(key):
                res = lensing.stream_born_lensing_from_key(
                    gls, key, z_eff, w_lens, chi, h_over_h0, omega_m0, ncorr=ncorr, variances=variances,
                    lmax=lmax, grid="GL", dtype=rdtype, quadrature=False, checkpoint=False, nthreads=nthreads,
                )
                if base_mode == "stream_to_alm":
                    return lensing.kappa_to_shear_alm(res.kappa_sources, lmax=lmax, nthreads=nthreads)
                return lensing.kappa_to_shear(
                    res.kappa_sources, lmax=lmax, nside=nside, pixwin_ratio=pw_use, nthreads=nthreads
                )
            return fwd, ("hpx_map" if base_mode == "stream_to_hpx" else "alm")

        if base_mode == "gl_to_alm":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, lmax=lmax, grid="GL", gl_oversample=1.0, nthreads=nthreads,
                    sht_backend=sht_backend,
                )
                kappa = lensing.born_lensing(
                    deltas, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
                ).kappa_sources
                shear_alm = lensing.kappa_to_shear_alm(kappa, lmax=lmax, nthreads=nthreads)
                return shear_alm
            return fwd, "alm"

        raise ValueError(f"Unknown mode: {mode}")

    fwd_fn, out_kind = _build_forward()
    is_stream = base_mode.startswith("stream")

    def make_key(seed):
        return jax.random.key(seed)

    def draw(key):
        if latents == "jax_normal":  # threefry normals, the cost before `white_noise_latents`
            return jax.random.normal(key, (n_shells, n_real), dtype=rdtype)
        return lognormal.white_noise_latents(key, lmax, shape=(n_shells,), dtype=rdtype)

    if is_stream:
        fwd_with_rng = jax.jit(fwd_fn)
        fwd_jit = fwd_with_rng
        z_warm = make_key(1000)
    else:
        fwd_jit = jax.jit(fwd_fn)

        @jax.jit
        def fwd_with_rng(key):
            return fwd_fn(draw(key))

        rng = np.random.default_rng(1000)
        z_warm = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=rdtype)

    # Cold compile + first run
    t_c0 = time.perf_counter()
    y_warm = fwd_jit(z_warm)
    y_warm.block_until_ready()
    t_compile = time.perf_counter() - t_c0
    out_dtype = str(y_warm.dtype)
    del y_warm

    # Steady-state per-realization timing from explicit latents (streamed modes: from a key)
    times = []
    for r in range(nruns):
        t_start = time.perf_counter()
        y = fwd_jit(z_warm)
        y.block_until_ready()
        times.append(time.perf_counter() - t_start)
        del y

    # Steady-state including drawing the normals from a fresh key (apples-to-apples with GLASS)
    yw2 = fwd_with_rng(make_key(2000))
    yw2.block_until_ready()
    del yw2
    times_rng = []
    for r in range(nruns):
        key_r = make_key(2001 + r)
        t_start = time.perf_counter()
        y = fwd_with_rng(key_r)
        y.block_until_ready()
        times_rng.append(time.perf_counter() - t_start)
        del y

    rss_forward = _peak_rss_mb()

    # Optional per-stage timing breakdown
    stages = None
    if run_stages:
        stages = {}
        fn_rng = jax.jit(draw)
        run_stages = run_stages and not is_stream
        fn_corr = jax.jit(lambda z: lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr))
        is_gl = base_mode.startswith("gl")
        oversample = 1.25 if base_mode == "gl125_to_hpx" else 1.0
        fn_syn_ln = jax.jit(
            lambda a: lognormal.gaussian_alms_to_lognormal_shells(
                a, variances, nside if not is_gl else None, lmax=lmax,
                grid="GL" if is_gl else "healpix", gl_oversample=oversample, nthreads=nthreads,
            )
        )
        fn_born = jax.jit(lambda d: lensing.born_lensing(
            d, z_eff, w_lens, chi, h_over_h0, omega_m0, quadrature=False, nz_weights=last_plane, return_shells=False
        ).kappa_sources)
        if is_gl:
            fn_kalm = jax.jit(lambda k: lensing.kappa_to_alm(k, lmax=lmax, nthreads=nthreads))
        else:
            kw_w = "uniform" if base_mode == "hpx_unif3" else w_pix
            kw_ni = 3 if base_mode == "hpx_unif3" else (1 if base_mode == "hpx_pix1" else 0)
            fn_kalm = jax.jit(lambda k: lensing.kappa_to_alm(k, lmax=lmax, niter=kw_ni, weights=kw_w, nthreads=nthreads))
        fn_salm = jax.jit(lambda ka: lensing.kappa_alm_to_shear_alm(ka, lmax=lmax, pixwin_ratio=pw_use if out_kind == "hpx_map" else None))
        fn_s2map = jax.jit(lambda sa: sht.alm2map(sa, nside, lmax=lmax, spin=2, nthreads=nthreads))

        def _med(fn, arg):
            res = fn(arg); res.block_until_ready()
            ts = []
            for _ in range(min(3, max(2, nruns))):
                t0 = time.perf_counter()
                res = fn(arg); res.block_until_ready()
                ts.append(time.perf_counter() - t0)
            return res, float(np.median(ts))

        z_s, stages["jax_rng_s"] = _med(fn_rng, make_key(42))
        alms_s, stages["correlate_latents_s"] = _med(fn_corr, z_s)
        deltas_s, stages["syn_and_lognormal_s"] = _med(fn_syn_ln, alms_s)
        del alms_s
        kappas_s, stages["born_s"] = _med(fn_born, deltas_s)
        del deltas_s
        kalm_s, stages["kappa_to_alm_s"] = _med(fn_kalm, kappas_s[-1])
        del kappas_s
        salm_s, stages["ks_filter_s"] = _med(fn_salm, kalm_s)
        del kalm_s
        if out_kind == "hpx_map":
            g_s, stages["shear_alm2map_s"] = _med(fn_s2map, salm_s)
            del g_s
        else:
            stages["shear_alm2map_s"] = 0.0
        del salm_s, z_s
        gc.collect()

    # Gradient benchmarks
    t_grad_engine = None
    t_grad_masked = None
    t_grad_masked_niter3 = None
    if run_grad:
        # 1) Pure engine value_and_grad (L2 scalar loss on engine output)
        def engine_loss(z):
            y = fwd_fn(z)
            if out_kind == "alm":
                return jnp.sum(jnp.real(jnp.conj(y) * y))
            return jnp.mean(y * y)

        vg_eng = jax.jit(jax.value_and_grad(engine_loss))
        _, gr = vg_eng(z_warm)
        gr.block_until_ready()
        del gr
        t_ge = []
        for _ in range(min(3, max(1, nruns))):
            t0 = time.perf_counter()
            _, gr = vg_eng(z_warm)
            gr.block_until_ready()
            t_ge.append(time.perf_counter() - t0)
            del gr
        t_grad_engine = float(np.median(t_ge))

        # 2) Masked shear bandpower gradient (for nside <= 2048 and map outputs)
        if out_kind == "hpx_map" and nside <= 1024:
            npix = sht.nside2npix(nside)
            theta, _ = hp.pix2ang(nside, np.arange(npix))
            mask = jnp.asarray((theta < math.pi / 3.0).astype(np.float32 if use_f32 else np.float64))
            ell = np.arange(lmax + 1)
            band = jnp.asarray(((ell >= 100) & (ell <= min(300, lmax))).astype(np.float32 if use_f32 else np.float64))
            band = band / jnp.sum(band)
            wp = jnp.asarray(sht.load_pixel_weights(nside), dtype=rdtype)

            def masked_loss_pix1(z):
                gamma = fwd_fn(z)
                g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=1, weights=wp, nthreads=nthreads)
                return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

            vg_m1 = jax.jit(jax.value_and_grad(masked_loss_pix1))
            _, gr = vg_m1(z_warm); gr.block_until_ready(); del gr
            t0 = time.perf_counter()
            _, gr = vg_m1(z_warm); gr.block_until_ready(); del gr
            t_grad_masked = time.perf_counter() - t0

            if base_mode in ("hpx_unif3", "hpx_pix1", "gl_to_hpx") and not use_f32:
                def masked_loss_u3(z):
                    gamma = fwd_fn(z)
                    g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=3, nthreads=nthreads)
                    return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

                vg_m3 = jax.jit(jax.value_and_grad(masked_loss_u3))
                _, gr = vg_m3(z_warm); gr.block_until_ready(); del gr
                t0 = time.perf_counter()
                _, gr = vg_m3(z_warm); gr.block_until_ready(); del gr
                t_grad_masked_niter3 = time.perf_counter() - t0

    return {
        "code": "narcissus",
        "mode": mode,
        "latents": latents,
        "sht_backend": sht_backend,
        "ducc0_version": ducc0.__version__,
        "ducc0_file": ducc0.__file__,
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "out_dtype": out_dtype,
        "t_solve_s": t_solve,
        "t_compile_s": t_compile,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times_rng)),
        "t_realization_with_rng_std_s": float(np.std(times_rng)),
        "t_grad_engine_s": t_grad_engine,
        "t_grad_masked_s": t_grad_masked,
        "t_grad_masked_niter3_s": t_grad_masked_niter3,
        "peak_rss_forward_mb": rss_forward,
        "peak_rss_mb": _peak_rss_mb(),
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", choices=["glass", "glass_jax", "healpy", "flask", "colore", "jax_fli", "narcissus"], required=True)
    parser.add_argument("--mode", default="gl_to_hpx_f64")
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--lmax", type=int, default=None)
    parser.add_argument("--nruns", type=int, default=5)
    parser.add_argument("--nthreads", type=int, default=8)
    parser.add_argument("--skip-solve", action="store_true")
    parser.add_argument("--no-grad", action="store_true")
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--latents", default="white_noise", choices=["white_noise", "jax_normal"])
    parser.add_argument("--sht-backend", default="ducc0", choices=["ducc0", "shtns"])
    parser.add_argument("--flask-bin", default=os.environ.get("FLASK_BIN", "flask"))
    parser.add_argument("--colore-bin", default=os.environ.get("COLORE_BIN", "CoLoRe"))
    parser.add_argument("--n-grid", type=int, default=512)
    parser.add_argument("--r-smooth-cells", type=float, default=0.5)
    parser.add_argument("--mesh", type=int, default=256)
    args = parser.parse_args()
    lmax = args.lmax if args.lmax is not None else 2 * args.nside
    if args.code in ("glass", "glass_jax"):
        backend = "jax" if args.code == "glass_jax" else "numpy"
        res = run_glass(args.nside, lmax, args.nruns, args.nthreads, args.skip_solve, backend=backend)
    elif args.code == "healpy":
        res = run_healpy(args.nside, lmax, args.nruns, args.nthreads)
    elif args.code == "jax_fli":
        res = run_jaxfli(args.nside, args.mesh, args.nthreads, args.nruns)
    elif args.code == "colore":
        res = run_colore(args.nside, args.n_grid, args.nthreads, args.colore_bin, args.r_smooth_cells)
    elif args.code == "flask":
        res = run_flask(args.nside, lmax, args.nruns, args.nthreads, args.flask_bin)
    else:
        res = run_narcissus(
            args.mode, args.nside, lmax, args.nruns, args.nthreads,
            args.skip_solve, not args.no_grad, args.stages, latents=args.latents, sht_backend=args.sht_backend,
        )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
