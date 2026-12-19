"""Validate `narcissus.fields.nbody` lightcone shells against the Takahashi et al. (2017) N-body lightcones.

The reference is the full-sky Gadget-2 ray-tracing suite of Takahashi et al. (2017,
ApJ 850, 24): WMAP9 cosmology, 42 lens shells 150 Mpc/h thick, HEALPix `nside` 4096.
Every model is run on the same shells, in the same cosmology, from the same linear
power spectrum, and compared on the same pixelisation (`nside` 1024):

* `lognormal`: `narcissus.fields.lognormal` fed the shell spectra measured on the reference,
  so it reproduces their two-point statistics by construction;
* `lpt`: `narcissus.fields.nbody.lpt_shells` (2LPT);
* `pm-<N>`: `narcissus.fields.nbody.pm_shells` with `N` particle-mesh steps.

Stages (run in this order; each reads what the previous wrote under the working
directory named by the environment variable `NBODY_WORK`):

  truth      read the reference shells (`r000`), average them to `nside` 1024 and 2048,
             measure all shell auto- and cross-spectra                          [CPU]
  simulate   run one nbody model for two seeds; time the second (steady state)  [GPU]
  lognormal  lognormal shells from the reference spectra                         [CPU]
  compare    shell spectra, one-point moments, Born convergence spectra, moments,
             peak and minimum counts for each model against the reference;
             writes `validation/results/nbody_validation.json` and the figures             [CPU]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ["NBODY_WORK"])
H = 0.7
COSMO_KW = dict(omega_m=0.279, omega_b=0.046, h=H, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0, w0=-1.0)
N_SHELLS = 20
CHI_EDGES = np.arange(N_SHELLS + 1) * 150.0 / H  # Mpc
NSIDE = 1024
LMAX = 2 * NSIDE
NPIX_RAW = 12 * 4096**2
HEADER_BYTES = 42 * 16
SHELL_BYTES = 12 + 4 * NPIX_RAW + 8


def linear_pk() -> tuple[np.ndarray, np.ndarray]:
    """Reference linear power spectrum at z = 0, in Mpc^-1 and Mpc^3."""
    k, pk = np.loadtxt(WORK / "takahashi" / "linear_matter_pk.txt", unpack=True)
    return k * H, pk / H**3


# ---------------------------------------------------------------------------
# Stage: truth
# ---------------------------------------------------------------------------


def stage_truth(args) -> None:
    import healpy as hp

    raw = WORK / "takahashi" / "r000_delta_shells_1-20.dat"
    out = WORK / "truth"
    out.mkdir(exist_ok=True)
    header = np.fromfile(raw, dtype=np.int32, count=4 * 42).reshape(42, 4)
    z_shell = header[:, 2].view(np.float32)[:N_SHELLS]
    maps = {1024: [], 2048: []}
    for i in range(N_SHELLS):
        offset = HEADER_BYTES + i * SHELL_BYTES
        marker = np.fromfile(raw, dtype=np.int32, count=3, offset=offset)
        assert marker[1] == i + 1, marker
        delta = np.fromfile(raw, dtype=np.float32, count=NPIX_RAW, offset=offset + 16)
        for nside in maps:
            maps[nside].append(hp.ud_grade(delta, nside).astype(np.float32))
        print(f"shell {i + 1}: z = {z_shell[i]:.4f}, mean {delta.mean():+.2e}, std {delta.std():.3f}", flush=True)
    for nside, m in maps.items():
        np.save(out / f"takahashi_r000_nside{nside}.npy", np.stack(m))
    np.save(out / "takahashi_z_shell.npy", z_shell)
    alm = np.stack([hp.map2alm(m, lmax=LMAX, iter=3) for m in maps[NSIDE]])
    cls = np.zeros((N_SHELLS, N_SHELLS, LMAX + 1))
    for i in range(N_SHELLS):
        for j in range(i + 1):
            cls[i, j] = cls[j, i] = hp.alm2cl(alm[i], alm[j])
    np.save(out / f"takahashi_r000_cls_nside{NSIDE}.npy", cls)


# ---------------------------------------------------------------------------
# Stage: simulate (GPU)
# ---------------------------------------------------------------------------


def stage_simulate(args) -> None:
    import healpy as hp
    import jax
    import jax.numpy as jnp

    # jax-fli runs in its default single precision; narcissus keeps float64 background tables.
    jax.config.update("jax_enable_x64", args.model != "jaxfli")
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    cosmo = theory.Cosmology(**COSMO_KW)
    k, pk = linear_pk()
    box = args.box / H
    kw = dict(box_size=box, chi_edges=CHI_EDGES, nside=args.nside_paint, n_blocks=args.n_blocks, margin=args.margin)
    if args.model in ("lpt", "jaxfli"):
        shells_fn = lambda d: nbody.lpt_shells(cosmo, d, **kw)  # noqa: E731
    else:
        kw.update(n_steps_init=args.steps_init, shells_per_step=args.shells_per_step, mesh_factor=args.mesh_factor)
        shells_fn = lambda d: nbody.pm_shells(cosmo, d, **kw)  # noqa: E731

    @jax.jit
    def run(latents):
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        return shells_fn(delta)

    if args.model == "jaxfli":
        run = _jaxfli_lightcone(args)

    out = WORK / "models"
    out.mkdir(exist_ok=True)
    timings = []
    for seed in range(args.seed, args.seed + args.n_seeds):
        latents = jax.random.normal(jax.random.key(seed), (args.n,) * 3, dtype=jnp.float32)
        jax.block_until_ready(latents)
        t0 = time.perf_counter()
        shells = jax.block_until_ready(run(jax.random.key(seed) if args.model == "jaxfli" else latents))
        timings.append(time.perf_counter() - t0)
        shells = np.asarray(shells)
        print(f"seed {seed}: {timings[-1]:.1f} s; shell means {shells.mean(axis=1).round(4)}", flush=True)
        low = np.stack([hp.ud_grade(s, NSIDE) for s in shells]).astype(np.float32)
        np.save(out / f"{args.name}_seed{seed}_nside{NSIDE}.npy", low)
    stats = jax.devices()[0].memory_stats() or {}
    record = dict(
        name=args.name,
        model=args.model,
        n=args.n,
        box_mpc_h=args.box,
        nside_paint=args.nside_paint,
        steps_init=args.steps_init,
        shells_per_step=args.shells_per_step,
        mesh_factor=args.mesh_factor,
        first_call_s=timings[0],
        steady_s=float(np.median(timings[1:])),
        peak_bytes=stats.get("peak_bytes_in_use"),
        device=str(jax.devices()[0].device_kind),
    )
    print(json.dumps(record), flush=True)
    with open(out / f"{args.name}_timing.json", "w") as f:
        json.dump(record, f, indent=1)


def _jaxfli_lightcone(args):
    """`key -> shells` for jax-fli: 2LPT, double-kick-drift PM and 27-tile spherical painting.

    jax-fli draws its own white noise, so the realisation differs from narcissus'; the
    shells are its painted maps on the reference shell edges, normalised by their means.
    """
    import jax
    import jax.numpy as jnp
    import jax_cosmo as jc
    import jax_fli as jfli

    cosmo = jc.Cosmology(
        Omega_c=COSMO_KW["omega_m"] - COSMO_KW["omega_b"], Omega_b=COSMO_KW["omega_b"], h=H,
        n_s=COSMO_KW["n_s"], sigma8=COSMO_KW["sigma_8"], Omega_k=0.0, w0=-1.0, wa=0.0,
    )
    k, pk = np.loadtxt(WORK / "takahashi" / "linear_matter_pk.txt", unpack=True)
    lk, lpk = jnp.log(jnp.asarray(k)), jnp.log(jnp.asarray(pk))
    pk_fn = lambda kk: jnp.exp(jnp.interp(jnp.log(jnp.maximum(kk, 1e-6)), lk, lpk))  # noqa: E731
    edges = jnp.asarray(CHI_EDGES * H)
    ts = jnp.stack([jc.background.a_of_chi(cosmo, edges[:-1]), jc.background.a_of_chi(cosmo, edges[1:])])
    a_init = 0.1
    solver = jfli.DoubleKickDrift(
        interp_kernel=jfli.OnionTiler(painting=jfli.PaintingOptions(target="spherical"), drift_on_lightcone=True),
        t0=a_init, t1=1.0, n_steps=args.steps_init + N_SHELLS // args.shells_per_step,
    )

    def run(key):
        field = jfli.gaussian_initial_conditions(
            key, (args.n,) * 3, (args.box,) * 3, pk_fn=pk_fn, nside=args.nside_paint
        )
        dx, p = jfli.lpt(cosmo, field, ts=a_init, order=2)
        lightcone = jfli.nbody(cosmo, dx, p, ts=ts, solver=solver)
        maps = lightcone.array[jnp.argsort(lightcone.comoving_centers)]
        return maps / jnp.mean(maps, axis=1, keepdims=True) - 1.0

    return run


# ---------------------------------------------------------------------------
# Stage: lognormal
# ---------------------------------------------------------------------------


FLOORS = np.round(np.arange(-0.95, -0.25, 0.05), 2)


def _skewness_shift(variance: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """Shift `lambda` of a lognormal field with variance `variance` and reduced skewness `s3`.

    A shifted lognormal field `delta = lambda (exp(g - var_g / 2) - 1)` has reduced skewness
    `<delta^3> / <delta^2>^2 = 3 / lambda + variance / lambda^3`; solve for `1 / lambda`.
    """
    return np.array([1.0 / max(np.roots([v, 0.0, 3.0, -t]), key=lambda r: (abs(r.imag) < 1e-9, r.real)).real
                     for v, t in zip(variance, s3)])


def _truth_moments(cls_truth: np.ndarray) -> dict:
    """Per-shell pixel variance and reduced skewness of the reference shells at `nside` 1024, the
    fraction of pixels below a given floor, and the tree-level perturbation-theory skewness at 10 arcmin."""
    import healpy as hp

    shells = np.load(WORK / "truth" / f"takahashi_r000_nside{NSIDE}.npy", mmap_mode="r")
    var, s3, mins = [], [], []
    for d in shells:
        d = np.asarray(d, dtype=np.float64)
        var.append(np.var(d))
        s3.append(np.mean((d - d.mean()) ** 3) / np.var(d) ** 2)
        mins.append([float(np.mean(d < f)) for f in FLOORS])
    # Tree-level perturbation theory for a projected field smoothed on angular scale theta:
    # S3 = 36/7 - 3/2 (n + 2), with n = -2 - dln(sigma^2)/dln(theta) (Bernardeau 1995).
    ell = np.arange(cls_truth.shape[-1])
    theta = np.radians(np.array([9.0, 10.0, 11.0]) / 60.0)
    s3_pt, var_10 = [], []
    for i in range(cls_truth.shape[0]):
        sig2 = [np.sum((2 * ell + 1) / (4 * np.pi) * cls_truth[i, i] * hp.gauss_beam(t, lmax=ell[-1]) ** 2) for t in theta]
        n_eff = -2.0 - np.log(sig2[2] / sig2[0]) / np.log(theta[2] / theta[0])
        s3_pt.append(36.0 / 7.0 - 1.5 * (n_eff + 2.0))
        var_10.append(sig2[1])
    return dict(var=np.array(var), s3=np.array(s3), below=np.array(mins), s3_pt_10=np.array(s3_pt), var_10=np.array(var_10))


def stage_lognormal(args) -> None:
    """Lognormal shells with the reference spectra and shifts `--shifts`: `one` (lambda = 1),
    `calibrated` (each shell's lambda matches the reference shell's pixel skewness) or `pt`
    (lambda from tree-level perturbation theory at 10 arcmin, with no N-body skewness)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lognormal, sht

    cls = np.load(WORK / "truth" / f"takahashi_r000_cls_nside{NSIDE}.npy")
    cls[:, :, :2] = 0.0
    out = WORK / "models"
    out.mkdir(exist_ok=True)
    name = {"one": "lognormal", "calibrated": "lognormal-shift", "pt": "lognormal-shift-pt"}[args.shifts]
    record = {}
    if args.shifts == "one":
        shifts = np.ones(N_SHELLS)
    else:
        m = _truth_moments(cls)
        shifts = _skewness_shift(m["var"], m["s3"]) if args.shifts == "calibrated" else _skewness_shift(m["var_10"], m["s3_pt_10"])
        record = dict(
            truth_pixel_variance=m["var"].tolist(), truth_pixel_s3=m["s3"].tolist(),
            floors=FLOORS.tolist(), truth_fraction_below_floors=m["below"].tolist(), pt_s3_10arcmin=m["s3_pt_10"].tolist(),
            truth_variance_10arcmin=m["var_10"].tolist(),
        )
    print("shifts:", np.round(shifts, 3).tolist(), flush=True)
    kw = dict(ncorr=3, ncorr_full_below_ell=50)
    gls = lognormal.solve_gaussian_spectra(cls, jax.numpy.asarray(shifts), nthreads=args.threads, **kw)
    gls_np = np.asarray(gls)
    failed = np.flatnonzero(~np.isfinite(gls_np).all(axis=(1, 2)))
    negative = [int(np.sum(gls_np[i, i, 2:] < 0)) for i in range(N_SHELLS)]
    gls, factor = lognormal.ensure_positive_definite(gls)
    shrunk = int(np.sum(np.asarray(factor) < 1))
    print(f"failed solves {failed.tolist()}, negative Gaussian auto-spectrum multipoles {negative}, shrunk multipoles {shrunk}", flush=True)
    variances = lognormal.cl2var(jax.numpy.diagonal(gls, axis1=0, axis2=1).T)
    for seed in range(args.seed, args.seed + args.n_seeds):
        n_real = 2 * sht.nalm(LMAX) - LMAX - 1
        latents = jax.random.normal(jax.random.key(seed), (N_SHELLS, n_real))
        t0 = time.perf_counter()
        alms = lognormal.correlate_latents(gls, latents, lmax=LMAX, **kw)
        shells = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, NSIDE, lmax=LMAX, shifts=jax.numpy.asarray(shifts), nthreads=args.threads
        )
        shells = np.asarray(jax.block_until_ready(shells), dtype=np.float32)
        print(f"{name} seed {seed}: {time.perf_counter() - t0:.1f} s, NaN pixels {int(np.isnan(shells).sum())}", flush=True)
        np.save(out / f"{name}_seed{seed}_nside{NSIDE}.npy", shells)
    record.update(shifts=shifts.tolist(), failed_solves=failed.tolist(), negative_gaussian_multipoles=negative, shrunk_multipoles=shrunk)
    (out / f"{name}_shifts.json").write_text(json.dumps(record, indent=1))


# ---------------------------------------------------------------------------
# Stage: compare
# ---------------------------------------------------------------------------

# Survey-like settings: source plane (index of the shell edge), area, source density
# (arcmin^-2) and shape noise per component.
SURVEYS = {
    "UNIONS-like": dict(edge=11, area_deg2=3500.0, n_gal=7.0, sigma_e=0.30),
    "Euclid-like": dict(edge=16, area_deg2=14000.0, n_gal=30.0, sigma_e=0.26),
}
SMOOTHING_ARCMIN = (2.0, 5.0, 10.0)
SHELLS_SHOWN = (2, 5, 9, 15)
ELL_EDGES = np.unique(np.geomspace(8, LMAX, 25).astype(int))
PEAK_NU = np.linspace(-4.0, 6.0, 21)
PDF_NU = np.linspace(-4.0, 6.0, 41)


def _born_weights(chi_sources: np.ndarray) -> np.ndarray:
    """Born weights `(len(chi_sources), S)` of the reference shells (16-node quadrature per shell)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import lensing, nbody

    bg = nbody.background(theory.Cosmology(**COSMO_KW))
    d_h = 299792.458 / 100.0 / H
    centres = 0.5 * (CHI_EDGES[1:] + CHI_EDGES[:-1])
    a = np.asarray(bg.a_of_chi(jax.numpy.asarray(centres)))
    z = 1.0 / a - 1.0
    e = np.asarray(bg.at(bg.e, jax.numpy.asarray(a)))
    w = lensing.born_weights(
        chi_sources / d_h, z, np.ones_like(z), centres / d_h, e, COSMO_KW["omega_m"], chi_edges=CHI_EDGES / d_h
    )
    return np.asarray(w)


def _binned_cl(cl: np.ndarray) -> np.ndarray:
    ell = np.arange(len(cl))
    return np.array([np.mean(cl[(ell >= lo) & (ell < hi)]) for lo, hi in zip(ELL_EDGES[:-1], ELL_EDGES[1:])])


def _extrema(m: np.ndarray, neighbours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel indices of local maxima and minima over the 8 HEALPix neighbours."""
    nb = m[neighbours]
    nb = np.where(neighbours >= 0, nb, np.nan)
    with np.errstate(invalid="ignore"):
        peaks = np.flatnonzero(np.all((m[None] > nb) | np.isnan(nb), axis=0))
        minima = np.flatnonzero(np.all((m[None] < nb) | np.isnan(nb), axis=0))
    return peaks, minima


def _map_statistics(m: np.ndarray, sigma_ref: float, neighbours: np.ndarray, patch: np.ndarray) -> dict:
    """Moments, PDF, peak and minimum counts of a map, on the full sky and in 12 patches."""
    nu = m / sigma_ref
    peaks, minima = _extrema(m, neighbours)
    out = {}
    for name, idx in (("all", slice(None)),) + tuple((f"p{i}", patch == i) for i in range(12)):
        x = nu[idx]
        pk = nu[peaks][patch[peaks] == int(name[1:])] if name != "all" else nu[peaks]
        mn = nu[minima][patch[minima] == int(name[1:])] if name != "all" else nu[minima]
        out[name] = dict(
            var=float(np.var(m[idx])),
            s3=float(np.mean((x - x.mean()) ** 3) / np.var(x) ** 2),
            pdf=np.histogram(x, PDF_NU)[0].tolist(),
            peaks=np.histogram(pk, PEAK_NU)[0].tolist(),
            minima=np.histogram(mn, PEAK_NU)[0].tolist(),
        )
    return out


def _kappa_statistics(kappa: np.ndarray, survey: str, setup: dict, transfer: np.ndarray | None = None) -> dict:
    """Convergence spectrum and smoothed-map statistics, noise-free and with survey shape noise.

    `transfer`, if given, multiplies the convergence harmonic coefficients first.
    """
    import healpy as hp

    alm = hp.map2alm(kappa, lmax=LMAX, iter=1)
    if transfer is not None:
        alm = hp.almxfl(alm, transfer)
    out = {"cl": _binned_cl(hp.alm2cl(alm)).tolist()}
    for th, b in setup["beams"].items():
        for noisy in (False, True):
            key = f"{th:g}arcmin" + ("+noise" if noisy else "")
            m = hp.alm2map(hp.almxfl(alm + setup["noise_alm"][survey] if noisy else alm, b), NSIDE, lmax=LMAX)
            sigma = setup["sigma_ref"].setdefault(f"{survey}|{key}", float(np.std(m)))
            out[key] = _map_statistics(m, sigma, setup["neighbours"], setup["patch"])
    return out


def _painting_transfer() -> np.ndarray:
    """Harmonic transfer of `nbody` painting relative to the reference pixelisation.

    Measured by painting 10^8 uniform random points bilinearly at `nside` 2048 and with
    nearest-pixel assignment at `nside` 4096 (the reference), both averaged to `nside`
    1024: the square root of the ratio of their shot-noise spectra, smoothed over 101
    multipoles. A smooth signal painted the same way is filtered by the same kernel.
    """
    w = np.load(WORK / "diag" / "window.npz")
    ratio = w["bilinear2048"] / w["ngp4096"]
    ratio[:2] = 1.0
    smooth = np.convolve(np.pad(ratio, 50, mode="edge"), np.ones(101) / 101, mode="valid")
    return np.sqrt(smooth[: LMAX + 1])


def _compare_setup() -> dict:
    import healpy as hp

    npix = 12 * NSIDE**2
    rng = np.random.default_rng(7)
    pix_area_arcmin2 = 4.0 * np.pi * (180.0 * 60.0 / np.pi) ** 2 / npix
    reference = WORK / "compare" / "sigma_ref.json"
    return dict(
        neighbours=hp.get_all_neighbours(NSIDE, np.arange(npix)).astype(np.int32),
        patch=(hp.ring2nest(NSIDE, np.arange(npix)) // NSIDE**2).astype(np.int8),
        weights=_born_weights(np.array([CHI_EDGES[s["edge"]] for s in SURVEYS.values()])),
        noise_alm={
            name: hp.map2alm(rng.normal(0.0, s["sigma_e"] / np.sqrt(s["n_gal"] * pix_area_arcmin2), npix), lmax=LMAX, iter=0)
            for name, s in SURVEYS.items()
        },
        beams={th: hp.gauss_beam(np.radians(th / 60.0), lmax=LMAX) for th in SMOOTHING_ARCMIN},
        sigma_ref=json.loads(reference.read_text()) if reference.exists() else {},
    )


def stage_compare(args) -> None:
    """Statistics of one model (`--name`; `truth` for the reference shells, `raytrace` for
    the reference ray-traced convergence), written to `compare/<name>.json`."""
    import healpy as hp

    out_dir = WORK / "compare"
    out_dir.mkdir(exist_ok=True)
    setup = _compare_setup()
    records = []
    if args.name == "raytrace":
        for r in range(10):
            rec = {"kappa": {}}
            for (sname, survey) in SURVEYS.items():
                f = WORK / "takahashi" / "kappa" / f"allskymap_nres12r{r:03d}.zs{survey['edge']}.kappa.dat"
                kappa = hp.ud_grade(np.fromfile(f, dtype=np.float32, count=NPIX_RAW, offset=24), NSIDE).astype(np.float64)
                rec["kappa"][sname] = _kappa_statistics(kappa, sname, setup)
            records.append(rec)
            print(f"raytrace r{r:03d} done", flush=True)
    else:
        transfer = _painting_transfer() if args.name.startswith("truth-painted") else None
        realisation = getattr(args, "realisation", "r000")
        files = [WORK / "truth" / f"takahashi_{realisation}_nside{NSIDE}.npy"] if args.name.startswith("truth") else [
            WORK / "models" / f"{args.name}_seed{seed}_nside{NSIDE}.npy" for seed in range(args.seed, args.seed + args.n_seeds)
        ]
        for f in files:
            shells = np.load(f, mmap_mode="r")
            rec = {"shell_cl": {}, "shell_s3": {}, "kappa": {}}
            for s in SHELLS_SHOWN:
                d = np.asarray(shells[s], dtype=np.float64)
                cl = hp.anafast(d, lmax=LMAX, iter=1)
                rec["shell_cl"][s] = _binned_cl(cl if transfer is None else cl * transfer**2).tolist()
                sm = hp.smoothing(d, fwhm=np.radians(10.0 / 60.0), iter=1)
                rec["shell_s3"][s] = [float(np.mean(d**3) / np.var(d) ** 2), float(np.mean((sm - sm.mean()) ** 3) / np.var(sm) ** 2)]
            for sname, w in zip(SURVEYS, setup["weights"]):
                kappa = np.tensordot(w, np.asarray(shells, dtype=np.float64), axes=(0, 0))
                rec["kappa"][sname] = _kappa_statistics(kappa, sname, setup, transfer)
            records.append(rec)
            print(f"{args.name} {f.name} done", flush=True)
    if args.name == "truth":
        (out_dir / "sigma_ref.json").write_text(json.dumps(setup["sigma_ref"]))
    timing = WORK / "models" / f"{args.name}_timing.json"
    result = {
        "ell_edges": ELL_EDGES.tolist(),
        "peak_nu": PEAK_NU.tolist(),
        "pdf_nu": PDF_NU.tolist(),
        "records": records,
        "timing": json.loads(timing.read_text()) if timing.exists() else None,
    }
    (out_dir / f"{args.name}.json").write_text(json.dumps(result))


def stage_window(args) -> None:
    """Shot-noise spectra of 10^8 uniform random points painted as `nbody` paints (bilinear,
    `nside` 2048) and as the reference is pixelised (nearest pixel, `nside` 4096), both
    averaged to `nside` 1024; their ratio is the painting kernel's harmonic transfer squared."""
    import healpy as hp
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import nbody

    rng = np.random.default_rng(1)
    n_points = 10**8
    spectra = {}
    for name, nside, bilinear in (("bilinear2048", 2048, True), ("ngp4096", 4096, False)):
        counts = np.zeros(12 * nside**2)
        for _ in range(10):
            theta = np.arccos(rng.uniform(-1, 1, n_points // 10))
            phi = rng.uniform(0, 2 * np.pi, n_points // 10)
            if bilinear:
                pix, w = nbody.healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), nside)
                counts += np.bincount(np.asarray(pix).ravel(), np.asarray(w).ravel(), counts.size)
            else:
                counts += np.bincount(hp.ang2pix(nside, theta, phi), minlength=counts.size)
        cl = hp.anafast(hp.ud_grade(counts / counts.mean() - 1.0, NSIDE), lmax=LMAX, iter=1)
        spectra[name] = cl / (4 * np.pi / n_points)
    (WORK / "diag").mkdir(exist_ok=True)
    np.savez(WORK / "diag" / "window.npz", **spectra)
    ratio = spectra["bilinear2048"] / spectra["ngp4096"]
    summary = {f"ell_{ell}": float(np.mean(ratio[ell - 50 : ell + 50])) for ell in (250, 500, 1000, 1500, 2000)}
    (ROOT / "validation" / "results" / "nbody_painting_window.json").write_text(json.dumps(summary, indent=1))
    print(summary)


# The reference lightcone takes each run of three shells (450 Mpc/h) from a separate N-body box
# with its own initial conditions, so shells in different boxes are uncorrelated.
REFERENCE_BOX_OF_SHELL = np.arange(N_SHELLS) // 3


def _nested_box_test(lmax: int, edges: np.ndarray) -> dict:
    """Adjacent-shell correlation of the reference and of PM shells, and the convergence power a
    PM lightcone loses when the correlation between shells in different reference boxes is removed."""
    import healpy as hp

    ell = np.arange(lmax + 1)

    def binned(cl):
        return np.array([np.mean(cl[(ell >= lo) & (ell < hi)]) for lo, hi in zip(edges[:-1], edges[1:])])

    def spectra(f):
        shells = np.load(f, mmap_mode="r")
        alm = [hp.map2alm(np.asarray(d, dtype=np.float64), lmax=lmax, iter=0) for d in shells]
        cls = np.zeros((N_SHELLS, N_SHELLS, lmax + 1))
        for i in range(N_SHELLS):
            for j in range(i + 1):
                cls[i, j] = cls[j, i] = hp.alm2cl(alm[i], alm[j])
        return cls

    def adjacent_r(cls):
        return [(binned(cls[i, i + 1]) / np.sqrt(binned(cls[i, i]) * binned(cls[i + 1, i + 1]))).tolist() for i in range(N_SHELLS - 1)]

    truth = spectra(WORK / "truth" / f"takahashi_r000_nside{NSIDE}.npy")
    pm = [spectra(WORK / "models" / f"pm-n512-L1000_seed{seed}_nside{NSIDE}.npy") for seed in (100, 101, 102)]
    same_box = REFERENCE_BOX_OF_SHELL[:, None] == REFERENCE_BOX_OF_SHELL[None, :]
    weights = _born_weights(np.array([CHI_EDGES[s["edge"]] for s in SURVEYS.values()]))
    loss = {}
    for (name, _), w in zip(SURVEYS.items(), weights):
        full = [np.einsum("i,j,ijl->l", w, w, c) for c in pm]
        cut = [np.einsum("i,j,ijl->l", w, w, c * same_box[:, :, None]) for c in pm]
        loss[name] = np.mean([binned(f) / binned(c) for f, c in zip(full, cut)], axis=0).tolist()
    return dict(
        box_of_shell=REFERENCE_BOX_OF_SHELL.tolist(),
        adjacent_r_truth=adjacent_r(truth),
        adjacent_r_pm=np.mean([adjacent_r(c) for c in pm], axis=0).tolist(),
        kappa_power_full_over_same_box_only=loss,
    )


def stage_lowell(args) -> None:
    """Shell power at 30 <= ell <= 300 of the reference and of `--models`, each against theory.

    Theory: CAMB with Takahashi et al. (2012) halofit, without the Limber approximation, for the
    same volume-weighted top-hat shells (`nbody.shell_windows`). Writes `validation/results/nbody_lowell.json`.
    """
    import camb
    import healpy as hp
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import lensing, nbody

    lmax = 400
    cosmo = theory.Cosmology(**COSMO_KW)
    windows = nbody.shell_windows(cosmo, CHI_EDGES)
    cache = WORK / "lowell"
    cache.mkdir(exist_ok=True)
    if not (cache / "theory.npy").exists():
        t0 = time.perf_counter()
        h2 = H**2
        pars = camb.set_params(
            H0=100 * H, ombh2=COSMO_KW["omega_b"] * h2, omch2=(COSMO_KW["omega_m"] - COSMO_KW["omega_b"]) * h2,
            ns=COSMO_KW["n_s"], As=2e-9, mnu=0.0, num_massive_neutrinos=0, WantTransfer=True,
        )
        pars.set_matter_power(redshifts=[0.0], kmax=10.0)
        sigma8 = camb.get_results(pars).get_sigma8_0()
        pars.InitPower.set_params(As=2e-9 * (COSMO_KW["sigma_8"] / sigma8) ** 2, ns=COSMO_KW["n_s"])
        pars.NonLinear = camb.model.NonLinear_both
        pars.NonLinearModel.set_params(halofit_version="takahashi")
        cls = lensing.camb_matter_shell_cls(pars, lmax, windows, target="delta_tot", limber=False)
        np.save(cache / "theory.npy", np.diagonal(cls, axis1=0, axis2=1).T)
        print(f"theory: {time.perf_counter() - t0:.0f} s", flush=True)
    cl_theory = np.load(cache / "theory.npy")

    edges = np.unique(np.geomspace(30, 300, 9).astype(int))
    ell = np.arange(lmax + 1)

    def binned(cl):
        return np.array([np.mean(cl[(ell >= lo) & (ell < hi)]) for lo, hi in zip(edges[:-1], edges[1:])])

    theory_binned = np.array([binned(c) for c in cl_theory])
    result = {"ell_edges": edges.tolist(), "z_shell": [float(w.zeff) for w in windows], "models": {}}
    sources = {"truth": [WORK / "truth" / f"takahashi_r000_nside{NSIDE}.npy"]}
    for m in args.models:
        sources[m] = sorted((WORK / "models").glob(f"{m}_seed*_nside{NSIDE}.npy"))
    for name, files in sources.items():
        f_cache = cache / f"{name}.npy"
        if not f_cache.exists():
            measured = []
            for f in files:
                shells = np.load(f, mmap_mode="r")
                measured.append([hp.alm2cl(hp.map2alm(np.asarray(d, dtype=np.float64), lmax=lmax, iter=0)) for d in shells])
                print(f.name, flush=True)
            np.save(f_cache, np.array(measured))
        ratio = np.array([[binned(c) for c in real] for real in np.load(f_cache)]) / theory_binned[None]
        result["models"][name] = dict(
            n_realisations=len(ratio),
            ratio_mean=ratio.mean(axis=0).tolist(),
            ratio_std=ratio.std(axis=0, ddof=1).tolist() if len(ratio) > 1 else None,
        )
    result["nested_boxes"] = _nested_box_test(lmax, edges)
    (ROOT / "validation" / "results" / "nbody_lowell.json").write_text(json.dumps(result, indent=1))
    print("wrote validation/results/nbody_lowell.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["truth", "simulate", "lognormal", "window", "compare", "lowell"])
    parser.add_argument("--name", default="pm")
    parser.add_argument("--model", choices=["lpt", "pm", "jaxfli"], default="pm")
    parser.add_argument("--n", type=int, default=256, help="particles per axis")
    parser.add_argument("--box", type=float, default=1000.0, help="box side in Mpc/h")
    parser.add_argument("--nside-paint", type=int, default=2048)
    parser.add_argument("--steps-init", type=int, default=4)
    parser.add_argument("--shells-per-step", type=int, default=1)
    parser.add_argument("--mesh-factor", type=int, default=2)
    parser.add_argument("--n-blocks", type=int, default=8)
    parser.add_argument("--margin", type=float, default=64.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-seeds", type=int, default=2, help="realisations per model to compare")
    parser.add_argument("--shifts", choices=["one", "calibrated", "pt"], default="one", help="lognormal shifts")
    parser.add_argument("--models", nargs="*", default=[], help="models for the low-ell shell spectra")
    args = parser.parse_args()
    stages = {
        "truth": stage_truth,
        "simulate": stage_simulate,
        "lognormal": stage_lognormal,
        "window": stage_window,
        "compare": stage_compare,
        "lowell": stage_lowell,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()
