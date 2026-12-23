"""Benchmark `narcissus.observe.selection` against the codes the field uses for the same steps.

Cases (each run in a fresh process so peak memory is clean):

- `cls`: expected pseudo-spectrum of a selected field. `selection.expected_cls`
  against the NaMaster mode-coupling matrix (`NmtWorkspace` + `couple_cell`),
  for one tracer and for a 20-shell variable-depth sample.
- `contaminate`: a contaminated galaxy catalogue from a density field and 8
  templates. narcissus (`template_selection` + `clustering.sample_uniform_randoms`)
  against `sys_mapping` (`apply_contamination` + GLASS sampling) and `regressis`
  (thinning a denser mock with `create_flag_imaging_systematic`).
- `photometry`: per-object flux errors from depth and seeing, `selection.flux_error`
  against `photerr`, and both against the DR9 ratio of galaxy to point-source depth.
- `throughput`: `selection.selection_function` population x pixel x draw rate.

Usage:
    python validation/bench_selection.py all                     # every CPU case, each in a fresh process
    python validation/bench_selection.py case throughput gpu     # in the GPU environment
    python validation/bench_selection.py derived                 # capability rows and validation-derived rows
Every case merges its rows into validation/results/landscape/selection.json.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

if "gpu" in sys.argv:
    # The GPU environment's JAX cannot load the jaxbind SHT primitives; selection_function uses none of them.
    import types

    for _name in ("narcissus.fields.sht", "narcissus.fields.lognormal", "narcissus.galaxies.clustering"):
        sys.modules[_name] = types.ModuleType(_name)

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies import clustering
from narcissus.observe import selection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_selection import RESULTS, _galaxy_cl, dr9_conditions, dr9_south, dr9_templates, population  # noqa: E402

jax.config.update("jax_enable_x64", True)
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
HARDWARE = os.environ.get("BENCH_HARDWARE", f"Narval {platform.node()}, {NCPU} CPU cores")


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _steady(fn, repeat=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    return (time.perf_counter() - t0) / repeat, out


def _row(stage, code, version, problem, metric, value, units, command, note=""):
    return dict(stage=stage, code=code, version=version, problem=problem, metric=metric, value=value, units=units,
                hardware=HARDWARE, command=command, note=note)


def _version(mod):
    import importlib.metadata as md

    try:
        return md.version(mod)
    except md.PackageNotFoundError:
        return "git"


def case_cls(nside: int, code: str, nshell: int) -> list[dict]:
    lmax = 2 * nside
    lw = 3 * nside - 1
    cl = _galaxy_cl(lw)
    rng = np.random.default_rng(0)
    geo = dr9_south(min(nside, 256))
    mask = geo["mask"] if nside == 256 else (hp.ud_grade(geo["mask"], nside) > 0.5).astype(float)
    t, _ = dr9_templates(geo)
    sel = np.asarray(selection.template_selection(t, rng.normal(0, 0.03, t.shape[0])))
    if nside != 256:
        sel = hp.ud_grade(sel, nside)
    vis = np.stack([sel * (1 + 0.02 * s * rng.normal(size=sel.size)) for s in range(nshell)]) * mask
    cls = np.tile(cl, (nshell, nshell, 1)) * np.exp(-0.5 * np.subtract.outer(np.arange(nshell), np.arange(nshell)) ** 2)[..., None]
    w, c = selection.overdensity_weights(jnp.asarray(vis), jnp.asarray(mask))
    problem = f"nside {nside}, lmax_out {lmax}, window lmax {lw}, {nshell} shell(s), DR9 south footprint"
    cmd = f"python validation/bench_selection.py case cls {nside} {code} {nshell}"
    rows = []
    if code == "narcissus":
        f = lambda: np.asarray(selection.expected_cls(jnp.asarray(cls), w, lmax=lmax, offset_a=c, window_lmax=lw, nthreads=NCPU))
        dt, out = _steady(f, repeat=2)
        np.save(Path(os.environ["SLURM_TMPDIR"] if "SLURM_TMPDIR" in os.environ else "/tmp") / f"cls_{nside}_{nshell}.npy", out)
        rows += [_row("expected pseudo-spectrum", "narcissus.observe.selection.expected_cls", "branch selection", problem,
                      "wall time", dt, "s", cmd, "steady state, jit-free numpy/ducc0 path"),
                 _row("expected pseudo-spectrum", "narcissus.observe.selection.expected_cls", "branch selection", problem,
                      "peak memory", _peak_mb(), "MB", cmd)]
    else:
        import pymaster as nmt

        b = nmt.NmtBin.from_nside_linear(nside, 1)
        npair = nshell * (nshell + 1) // 2
        t0 = time.perf_counter()
        fields = [nmt.NmtField(np.asarray(w[s]), None, spin=0, lmax=lw, lmax_mask=lw) for s in range(nshell)]
        pairs = [(i, j) for i in range(nshell) for j in range(i, nshell)][: min(npair, 3)]
        total = np.zeros(lw + 1)
        for i, j in pairs:
            wsp = nmt.NmtWorkspace.from_fields(fields[i], fields[j], b)
            total += (1 if i == j else 2) * wsp.couple_cell(cls[i, j][None])[0]
        dt = (time.perf_counter() - t0) / len(pairs) * npair
        total += hp.anafast(np.asarray(c), lmax=lw, iter=3)
        note = "steady state" if npair == len(pairs) else f"timed {len(pairs)} of {npair} shell-pair workspaces, scaled"
        rows += [_row("expected pseudo-spectrum", "NaMaster (pymaster) MCM", _version("pymaster"), problem, "wall time",
                      dt, "s", cmd, note),
                 _row("expected pseudo-spectrum", "NaMaster (pymaster) MCM", _version("pymaster"), problem, "peak memory",
                      _peak_mb(), "MB", cmd)]
        if npair == len(pairs):
            ours = np.load(Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / f"cls_{nside}_{nshell}.npy")
            rows.append(_row("expected pseudo-spectrum", "narcissus vs NaMaster", "", problem,
                             "max relative difference, 2 <= l <= lmax_out",
                             float(np.max(np.abs(ours[2:] / total[2 : lmax + 1] - 1))), "", cmd))
    return rows


def case_contaminate(code: str) -> list[dict]:
    nside, ngal = 1024, 0.3
    geo = dr9_south(256)
    t, _ = dr9_templates(geo)
    t = np.stack([hp.ud_grade(x, nside) for x in t])
    mask = (hp.ud_grade(geo["mask"], nside) > 0.5).astype(float)
    a = np.array([-0.04, -0.03, 0.03, 0.02, 0.03, -0.02, -0.01, -0.01])
    np.random.seed(1)
    delta = hp.synfast(_galaxy_cl(3 * nside - 1), nside, pixwin=False)
    problem = f"nside {nside}, 8 DR9 templates, linear multiplicative contamination, ~{ngal} arcmin^-2 over 9600 deg^2"
    cmd = f"python validation/bench_selection.py case contaminate {code}"
    if code == "narcissus":
        def f():
            sel = np.asarray(selection.template_selection(jnp.asarray(t), jnp.asarray(a))) * mask
            return clustering.sample_uniform_randoms(
                ngal, jax.random.key(0), visibility=sel * np.maximum(1.0 + delta, 0.0))[0].size
        version = "branch selection"
    elif code == "sys_mapping":
        from sys_mapping import apply_contamination
        from sys_mapping.glass_mocks import sample_positions_from_delta

        def f():
            dobs = np.asarray(apply_contamination(jnp.asarray(delta), jnp.asarray(t), jnp.zeros(8), jnp.asarray(a)))
            return sample_positions_from_delta(np.clip(dobs, -1, None), ngal, vis=mask, seed=0)[0].size
        version = _version("sys_mapping")
    else:
        from regressis.mocks import create_flag_imaging_systematic
        from regressis.weight import PhotoWeight

        sel = np.asarray(selection.template_selection(jnp.asarray(t), jnp.asarray(a))) * mask
        ra, dec, _ = clustering.sample_uniform_randoms(
            1.6 * ngal, jax.random.key(0), visibility=mask * np.maximum(1.0 + delta, 0.0))
        nest = hp.ring2nest(nside, np.arange(mask.size))
        wmap, mnest = np.zeros(mask.size), np.zeros(mask.size, bool)
        wmap[nest] = np.where(mask > 0, 1.0 / np.where(sel > 0, sel, 1.0), 0.0)
        mnest[nest] = mask > 0
        wsys = PhotoWeight(sys_weight_map=wmap, regions=["South"], mask_region={"South": mnest},
                           mean_density_region={"South": ngal * hp.nside2pixarea(nside, degrees=True) * 3600})
        mock = {"RA": ra, "DEC": dec}

        def f():
            return create_flag_imaging_systematic(mock, np.ones(ra.size, bool), wsys, seed=0)[1].sum()
        version = _version("regressis")
        problem += " (thinning a 1.6x denser pre-made mock; its sampling time excluded)"
    dt, n = _steady(f, repeat=2)
    return [_row("contaminated catalogue", code, version, problem, "wall time", dt, "s", cmd, f"{n} galaxies"),
            _row("contaminated catalogue", code, version, problem, "peak memory", _peak_mb(), "MB", cmd)]


def case_photometry() -> list[dict]:
    import pandas as pd
    import photerr

    geo = dr9_south(256)
    pix = np.flatnonzero(geo["mask"] > 0)
    rows = []
    cmd = "python validation/bench_selection.py case photometry"
    # DR9 GALDEPTH is the depth for a round exponential galaxy of half-light radius 0.45 arcsec.
    data = 10 ** (0.4 * (geo["depth"][:, pix] - geo["galdepth"][:, pix]))
    psf = geo["psf"][:, pix]
    ours = np.asarray(selection.flux_error(0.0, size=0.45, psf_fwhm=psf) / selection.flux_error(0.0))
    sig = psf / 2.3548
    auto = np.sqrt((sig**2 + (2.5 * 0.45) ** 2) / sig**2)
    gaap = np.sqrt((sig**2 + (0.45 / 0.6745) ** 2 + (0.7 / 2.3548) ** 2) / sig**2)
    for code, model in [("narcissus.observe.selection.flux_error", ours), ("photerr extendedType=auto", auto),
                        ("photerr extendedType=gaap", gaap)]:
        r = model / data
        rows.append(_row("photometric noise", code, _version("photerr") if "photerr" in code else "branch selection",
                         f"DR9 south, {pix.size} pixels: sigma(0.45 arcsec exp galaxy) / sigma(point source) vs DR9 GALDEPTH",
                         "median model/data ratio (16-84 percentile)", [float(np.median(r)), float(np.percentile(r, 16)),
                                                                      float(np.percentile(r, 84))], "", cmd))
    n = 1_000_000
    rng = np.random.default_rng(0)
    mag = rng.uniform(20, 25, (n, 3))
    depth = geo["depth"][:, pix].T[rng.integers(0, pix.size, n)]
    hlr = rng.uniform(0.1, 1.0, n)
    z_flux = jax.random.normal(jax.random.key(0), mag.shape)
    obs = jax.jit(lambda m, z, d, s: selection.observe_fluxes(m, z, depth=d, size=s, psf_fwhm=jnp.full(n, 1.2)))
    dt, _ = _steady(lambda: jax.block_until_ready(obs(jnp.asarray(mag), z_flux, jnp.asarray(depth), jnp.asarray(hlr))))
    prob = f"{n} galaxies, 3 bands, per-object depth, extended sources"
    rows.append(_row("photometric noise", "narcissus.observe.selection.observe_fluxes", "branch selection", prob, "wall time", dt, "s", cmd))
    df = pd.DataFrame({"g": mag[:, 0], "r": mag[:, 1], "z": mag[:, 2], "major": hlr, "minor": hlr,
                       "m5_g": depth[:, 0], "m5_r": depth[:, 1], "m5_z": depth[:, 2]})
    em = photerr.LsstErrorModel(nYrObs=1, nVisYr={b: 1 for b in "grz"}, m5={b: 24.0 for b in "grz"},
                                theta={b: 1.2 for b in "grz"}, sigmaSys=0.0, extendedType="auto",
                                m5Template="m5_{band}")
    dt_p, _ = _steady(lambda: em(df, random_state=0), repeat=1)
    rows.append(_row("photometric noise", "photerr LsstErrorModel", _version("photerr"), prob, "wall time", dt_p, "s", cmd,
                     "per-object depth via m5Template; PSF size is one value per band"))
    return rows


def case_throughput(device: str) -> list[dict]:
    pop = population()
    geo = dr9_south(128)
    pix = np.flatnonzero(geo["mask"] > 0)[:2048]
    n = 20000
    rng = np.random.default_rng(0)
    idx = rng.choice(pop["z"].size, n, replace=False)
    draws = 8

    def cut(m):
        return jax.nn.sigmoid((m["flux"][..., 1] - 0.4) / 0.02) * jax.nn.sigmoid((m["resolution"] - 0.3) / 0.03)

    lat = jax.random.normal(jax.random.key(0), (draws, n, pop["mag"].shape[1]))
    f = lambda: jax.block_until_ready(selection.selection_function(
        cut, {"mag": jnp.asarray(pop["mag"][idx]), "size": jnp.asarray(pop["hlr"][idx])}, jnp.asarray(pop["z"][idx]),
        lat, z_edges=jnp.linspace(0, 2, 41), conditions=dr9_conditions(geo, pix),
        batch_size=64 if device == "gpu" else 8))
    dt, _ = _steady(f, repeat=2)
    rate = pix.size * n * draws / dt
    cmd = f"python validation/bench_selection.py case throughput {device}"
    return [_row("physical selection", "narcissus.observe.selection.selection_function", "branch selection",
                 f"{n} galaxies x {pix.size} pixels x {draws} noise draws, 3 bands, smooth cut",
                 "throughput", rate, "galaxy-pixel-draws per s", cmd, f"{dt:.2f} s per call, device {jax.devices()[0]}")]


CASES = {"cls": lambda a: case_cls(int(a[0]), a[1], int(a[2])), "contaminate": lambda a: case_contaminate(a[0]),
         "photometry": lambda a: case_photometry(), "throughput": lambda a: case_throughput(a[0])}


OUT = RESULTS / "landscape" / "selection.json"

# What each code can do, from running it here (marked "measured") or from its documentation and source.
CAPABILITIES = [
    ("narcissus.observe.selection", "measured", "template (linear, exponential, quadratic, product), stellar obscuration and contamination; "
     "physical selection from extinction, depth and seeing through any cut; per-pixel n(z); exact expected pseudo-spectra "
     "for clustering, galaxy-galaxy lensing and convergence; truth and organised randoms; differentiable throughout except sampling"),
    ("NaMaster 3.0.1", "measured", "mode-coupling matrices and template deprojection; computes the coupling of any window "
     "but has no model of how a selection arises; one workspace per window pair, O(lmax^3)"),
    ("sys_mapping 1.4.7", "measured", "linear additive+multiplicative and per-template nonlinear contamination of an overdensity map, "
     "GLASS mocks, ISD, ElasticNet, MCMC fits; real-space two-point correction for linear models; no physical selection, no n(z) variation"),
    ("regressis 1.0.0", "measured", "random-forest, MLP and linear regression of target density on templates (k-fold); "
     "thins mocks by inverse weights; no physical selection, no n(z) variation"),
    ("SYSNet (sysnetdev)", "measured", "neural-network regression of density on templates with Poisson likelihood; mitigation only"),
    ("photerr 1.6.0", "measured", "LSST-style per-object magnitude errors with aperture/GAaP extended-source scaling and per-object depth; "
     "one PSF size per band (no seeing map); NumPy, not differentiable; no selection or spatial output"),
    ("CARDiAC 1.1.6", "measured", "Limber prediction of the clustering bias from anisotropic Gaussian n(z) (mean, width, interloper templates); "
     "full sky; needs SciPy < 1.14 and Numba (patched here)"),
    ("GLASS", "documentation", "accepts a visibility map when sampling positions; no selection model"),
    ("Balrog (DES) / Obiwan (DESI)", "documentation", "image-level injection that measures the transfer function and detection "
     "probability on real images; the most faithful selection but costs CPU-years and is not differentiable; not run here"),
    ("Euclid visibility mask", "documentation", "detection probability per position and redshift from depth maps and a luminosity "
     "function (Euclid prep. XCII); the same construction as selection_function, built for the spectroscopic survey; code not public"),
    ("KiDS organised randoms", "documentation", "SOM-based randoms (Johnston et al. 2021); code not public; reimplemented as "
     "selection.organised_visibility"),
]


def _merge(new: list[dict]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    keys = {(x["code"], x["problem"], x["metric"], x["hardware"]) for x in new}
    rows = [x for x in rows if (x["code"], x["problem"], x["metric"], x["hardware"]) not in keys] + new
    OUT.write_text(json.dumps(rows, indent=1))


def derived_rows() -> list[dict]:
    """Capability rows and the accuracy rows produced by the validation scripts."""
    rows = [_row("selection forward model", code, "", "capability survey", "capability", text, "", "", how)
            for code, how, text in CAPABILITIES]
    mit = RESULTS / "selection_mitigation.json"
    if mit.exists():
        cmd = "python validation/validate_selection_mitigation.py collect"
        for sc, d in json.loads(mit.read_text()).items():
            for m, v in d["methods"].items():
                prob = f"{sc} contamination injected into narcissus mocks, DR9 south templates, nside 256"
                rows += [_row("mitigation closure", m, "", prob, "max |bias| / sigma, l < 100",
                              v["max_abs_bias_over_sigma_ell_lt_100"], "", cmd, f"{v['n_mocks']} paired mocks"),
                         _row("mitigation closure", m, "", prob, "wall time per mock", v["time_s_per_mock"], "s", cmd)]
    car = RESULTS / "selection_vs_cardiac.json"
    if car.exists():
        d = json.loads(car.read_text())
        prob = f"anisotropic Gaussian n(z), mean-z shift rms {d['shift_rms']}, nside {d['nside']}, l in [50, 256]"
        cmd = "python validation/validate_selection.py cardiac"
        diff = np.abs(np.asarray(d["narcissus_delta_over_c"]) - np.asarray(d["cardiac_delta_over_c"]))
        rows += [_row("variable n(z) spectrum", "CARDiAC", "1.1.6", prob, "wall time", d["time_cardiac_s"], "s", cmd),
                 _row("variable n(z) spectrum", "narcissus.observe.selection.expected_cls", "branch selection", prob, "wall time",
                      d["time_narcissus_s"], "s", cmd, f"{d['n_shells']} shells, includes window transforms"),
                 _row("variable n(z) spectrum", "narcissus vs CARDiAC", "", prob, "max |Delta C/C difference|",
                      float(diff.max()), "", cmd)]
    return rows


def main() -> None:
    if sys.argv[1] == "case":
        rows = CASES[sys.argv[2]](sys.argv[3:])
        _merge(rows)
        for x in rows:
            print(f"{x['code']:45s} {x['metric']:30s} {x['value']} {x['units']}  [{x['problem'][:60]}]", flush=True)
        return
    if sys.argv[1] == "derived":
        _merge(derived_rows())
        return
    runs = []
    for nside in (256, 512, 1024, 2048):
        for nshell in (1, 20):
            if nside == 2048 and nshell == 20:
                continue
            runs += [["cls", str(nside), "narcissus", str(nshell)], ["cls", str(nside), "namaster", str(nshell)]]
    runs += [["contaminate", c] for c in ("narcissus", "sys_mapping", "regressis")]
    runs += [["photometry"], ["throughput", "cpu"]]
    for r in runs:
        res = subprocess.run([sys.executable, __file__, "case", *r], capture_output=True, text=True)
        print(res.stdout if res.returncode == 0 else f"case {r} failed:\n{res.stderr[-3000:]}", flush=True)


if __name__ == "__main__":
    main()
