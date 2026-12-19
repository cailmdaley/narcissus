"""Sub-grid accuracy of particle lightcones: PM, PM with a fitted PGD correction, and the N-body emulator.

Compares three ways of making `narcissus.fields.nbody` shells at the same particle spacing
(1.95 Mpc/h, the resolution the emulator was trained at) against the Takahashi et al. (2017)
N-body lightcone, with the statistics of `validate_nbody.py compare`:

* `pm`: `nbody.pm_shells`, one step per shell;
* `pgd`: the same with `pm_shells(..., pgd=...)`, the potential-gradient-descent shift
  (Dai, Feng & Seljak 2018) whose four parameters are fitted here by gradient descent
  through the lightcone, on the shells of reference realisation `r000`;
* `emulator`: `nbody.emulator_shells`, the field-level emulator of Jamieson et al. (2025).

The shells are painted and analysed at `nside` 1024; the reference passes through the same
painting kernel. PGD is fitted on `r000` and its own white-noise seed and checked on `r001`
and fresh seeds.

Stages (`NBODY_WORK` names the working directory, shared with `validate_nbody.py`):

  truth      reference shells of `--realisation` averaged to nside 1024, and their spectra
  window     harmonic transfer of bilinear painting at nside 1024 relative to the reference
  simulate   one model (`--model pm|pgd|emulator`) for `--n-seeds` seeds, timed
  fit        fit the PGD parameters to the reference shell spectra and skewness
  compare    statistics of one model against `--realisation` (validate_nbody.stage_compare)
  emubox     emulator box power spectrum at z = 0, 0.5, 1 against PM and HMcode-2020
  plot       figure and validation/results/subgrid_validation.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_nbody as vn  # noqa: E402

ROOT = vn.ROOT
WORK = vn.WORK
H = vn.H
NSIDE = vn.NSIDE
CHI_EDGES = vn.CHI_EDGES
N_SHELLS = vn.N_SHELLS
FIT_SHELLS = 5  # shells to z = 0.27, where the force resolution matters most
FIT_NSIDE = 512  # the fit paints at nside 512 to stay within 4 GB with its adjoint
FIT_ELL = (100, 1000)
SKEW_NSIDE = 256


def _peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def stage_truth(args) -> None:
    import healpy as hp

    raw = WORK / "takahashi" / f"{args.realisation}_delta_shells_1-20.dat"
    out = WORK / "truth"
    out.mkdir(exist_ok=True)
    maps = []
    for i in range(N_SHELLS):
        offset = vn.HEADER_BYTES + i * vn.SHELL_BYTES
        marker = np.fromfile(raw, dtype=np.int32, count=3, offset=offset)
        assert marker[1] == i + 1, marker
        delta = np.fromfile(raw, dtype=np.float32, count=vn.NPIX_RAW, offset=offset + 16)
        maps.append(hp.ud_grade(delta, NSIDE).astype(np.float32))
        print(f"{args.realisation} shell {i + 1}: std {delta.std():.3f}", flush=True)
    np.save(out / f"takahashi_{args.realisation}_nside{NSIDE}.npy", np.stack(maps))


def stage_window(args) -> None:
    """Shot-noise spectra of 10^8 uniform points painted bilinearly at `--nside` and with
    nearest-pixel assignment at nside 4096 averaged to `--nside`, in units of 4 pi / N."""
    import healpy as hp
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import nbody

    rng = np.random.default_rng(1)
    n_points = 10**8
    spectra = {}
    nside = args.nside
    npix = 12 * nside**2
    for name, bilinear in (("bilinear", True), ("ngp4096", False)):
        counts = np.zeros(npix)
        for _ in range(50):
            theta = np.arccos(rng.uniform(-1, 1, n_points // 50))
            phi = rng.uniform(0, 2 * np.pi, n_points // 50)
            if bilinear:
                pix, w = nbody.healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), nside)
                counts += np.bincount(np.asarray(pix).ravel(), np.asarray(w).ravel(), npix)
            else:
                # nearest pixel at nside 4096, summed into its parent (NESTED)
                parent = hp.nest2ring(nside, hp.ang2pix(4096, theta, phi, nest=True) // (4096 // nside) ** 2)
                counts += np.bincount(parent, minlength=npix)
        cl = hp.anafast(counts / counts.mean() - 1.0, lmax=2 * nside, iter=1)
        spectra[name] = cl / (4 * np.pi / n_points)
    (WORK / "diag").mkdir(exist_ok=True)
    np.savez(WORK / "diag" / f"window{nside}.npz", **spectra)


def _smooth(x: np.ndarray, width: int = 101) -> np.ndarray:
    return np.convolve(np.pad(x, width // 2, mode="edge"), np.ones(width) / width, mode="valid")


def painting_transfer(nside: int = NSIDE, nside_paint: int | None = None) -> np.ndarray:
    """Harmonic transfer of bilinear painting at `nside_paint` (default `nside`) relative to the reference pixelisation."""
    npaint = nside if nside_paint is None else nside_paint
    f_exact = WORK / "diag" / f"window{npaint}.npz"
    if npaint == 2048 and nside == 1024 and (WORK / "diag" / "window.npz").exists():
        w = np.load(WORK / "diag" / "window.npz")
        ratio = w["bilinear2048"] / w["ngp4096"]
    elif f_exact.exists():
        w = np.load(f_exact)
        ratio = w["bilinear"] / w["ngp4096"]
    else:
        w = np.load(WORK / "diag" / "window.npz")
        ratio = w["bilinear2048"] / w["ngp4096"]
    ratio[:2] = 1.0
    return np.sqrt(_smooth(ratio)[: 2 * nside + 1])


vn._painting_transfer = painting_transfer


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _setup(args, n_shells: int | None = None, nside: int = NSIDE):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    cosmo = theory.Cosmology(**vn.COSMO_KW)
    k, pk = vn.linear_pk()
    box = args.box / H
    edges = CHI_EDGES[: (n_shells or args.n_shells) + 1]
    kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=args.n_blocks, margin=args.margin, chunk_particles=args.chunk)

    def shells(latents, pgd=None):
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        if args.model == "emulator":
            return nbody.emulator_shells(cosmo, delta, shells_per_node=args.shells_per_step, tile=args.tile, **kw)
        return nbody.pm_shells(cosmo, delta, n_steps_init=args.steps_init, shells_per_step=args.shells_per_step,
                               mesh_factor=args.mesh_factor, pgd=pgd, **kw)

    return shells


def load_pgd(fit_name: str = "pgd"):
    import jax.numpy as jnp

    from narcissus.fields import nbody

    p = json.loads((WORK / "fit" / f"{fit_name}.json").read_text())["pgd"]
    return nbody.Pgd(**{k: jnp.asarray(v) for k, v in p.items()})


def stage_simulate(args) -> None:
    import healpy as hp
    import jax
    import jax.numpy as jnp

    nside_paint = args.nside_paint
    shells_fn = _setup(args, nside=nside_paint)
    pgd = load_pgd(args.fit_name) if args.model == "pgd" else None
    run = jax.jit(lambda lat: shells_fn(lat, pgd))
    out = WORK / "models"
    out.mkdir(exist_ok=True)
    timings = []
    for seed in range(args.seed, args.seed + args.n_seeds):
        latents = jax.random.normal(jax.random.key(seed), (args.n,) * 3, dtype=jnp.float32)
        jax.block_until_ready(latents)
        t0 = time.perf_counter()
        shells = np.asarray(jax.block_until_ready(run(latents)))
        timings.append(time.perf_counter() - t0)
        if nside_paint != NSIDE:
            shells = np.stack([hp.ud_grade(s, NSIDE) for s in shells]).astype(np.float32)
        shells = np.concatenate([shells, np.zeros((N_SHELLS - len(shells), shells.shape[1]), shells.dtype)])
        stats = jax.devices()[0].memory_stats() or {}
        peak_gpu = stats.get("peak_bytes_in_use", 0) / 1e9
        print(f"{args.name} seed {seed}: {timings[-1]:.1f} s, peak RSS {_peak_gb():.1f} GB, peak GPU {peak_gpu:.2f} GB; "
              f"means {shells[:args.n_shells].mean(axis=1).round(4)}", flush=True)
        np.save(out / f"{args.name}_seed{seed}_nside{NSIDE}.npy", shells.astype(np.float32))
    stats = jax.devices()[0].memory_stats() or {}
    dev = jax.devices()[0]
    record = dict(
        name=args.name, model=args.model, n=args.n, box_mpc_h=args.box, nside_paint=nside_paint,
        n_shells=args.n_shells, steps_init=args.steps_init, shells_per_step=args.shells_per_step,
        mesh_factor=args.mesh_factor, tile=args.tile, wall_s=timings,
        first_call_s=timings[0], steady_s=float(np.median(timings[1:])) if len(timings) > 1 else timings[0],
        peak_rss_gb=_peak_gb(), peak_gpu_gb=stats.get("peak_bytes_in_use", 0) / 1e9,
        cores=len(os.sched_getaffinity(0)), device=f"{dev.platform.upper()} {dev.device_kind}",
    )
    (out / f"{args.name}_timing.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1), flush=True)


# ---------------------------------------------------------------------------
# PGD fit
# ---------------------------------------------------------------------------


def _reference_targets(realisation: str, n_shells: int, nside: int) -> dict:
    """Reference shell spectra at `nside` (through the painting transfer) and skewness at nside 256."""
    import healpy as hp

    shells = np.load(WORK / "truth" / f"takahashi_{realisation}_nside{NSIDE}.npy", mmap_mode="r")
    transfer2 = painting_transfer(nside) ** 2
    cls, s3 = [], []
    for s in range(n_shells):
        d = hp.ud_grade(np.asarray(shells[s], dtype=np.float64), nside)
        cls.append(hp.anafast(d, lmax=2 * nside, iter=1) * transfer2)
        low = hp.ud_grade(d, SKEW_NSIDE)
        s3.append(np.mean(low**3) / np.mean(low**2) ** 1.5)
    return dict(cl=np.array(cls), s3=np.array(s3))


def _ell_bins(lmax_fit: int = FIT_ELL[1]):
    edges = np.unique(np.geomspace(FIT_ELL[0], lmax_fit, 15).astype(int))
    return edges


def stage_fit(args) -> None:
    """Fit `log alpha`, `mu`, `log k_l`, `log k_s` by L-BFGS with gradients through the lightcone.

    Loss: per shell, mean over log-spaced bins in `100 <= ell < fit_lmax` of the squared log ratio
    of shot-noise-subtracted model power to the reference power, plus the squared relative
    error of the pixel skewness at nside 256, summed over shells 2 to `fit_shells`.
    """
    import healpy as hp
    import jax
    import jax.numpy as jnp
    import scipy.optimize

    from narcissus.fields import nbody, sht

    n_shells, nside = args.fit_shells, args.fit_nside
    lmax = 2 * nside
    lmax_fit = min(args.fit_lmax, lmax)
    shells_fn = _setup(args, n_shells, nside)
    ref = _reference_targets(args.realisation, n_shells, nside)
    edges = _ell_bins(lmax_fit)
    ell = np.arange(lmax + 1)
    bin_matrix = np.stack([((ell >= lo) & (ell < hi)) / np.sum((ell >= lo) & (ell < hi)) for lo, hi in zip(edges[:-1], edges[1:])])
    ref_binned = ref["cl"] @ bin_matrix.T
    w = np.load(WORK / "diag" / f"window{nside}.npz")
    shot_shape = _smooth(w["bilinear"])[: lmax + 1]
    n_bar = args.n**3 / (args.box / H) ** 3
    n_shell = n_bar * 4 * np.pi * (CHI_EDGES[1 : n_shells + 1] ** 3 - CHI_EDGES[:n_shells] ** 3) / 3
    shot = (4 * np.pi / n_shell)[:, None] * shot_shape[None]
    ring2nest_low = jnp.asarray(hp.nest2ring(nside, np.arange(12 * nside**2)))  # nest-ordered pixels, as ring indices
    latents = jax.random.normal(jax.random.key(args.seed), (args.n,) * 3, dtype=jnp.float32)
    bins = jnp.asarray(bin_matrix)
    use = slice(1, n_shells)  # the nearest shell (0 to 150 Mpc/h) has too few modes and particles

    cpu_dev = jax.devices("cpu")[0]
    run_dev = jax.devices()[0]
    shot_cpu = jax.device_put(jnp.asarray(shot), cpu_dev)
    bins_cpu = jax.device_put(bins, cpu_dev)
    ref_binned_cpu = jax.device_put(jnp.asarray(ref_binned), cpu_dev)
    ref_s3_cpu = jax.device_put(jnp.asarray(ref["s3"]), cpu_dev)
    ring2nest_cpu = jax.device_put(ring2nest_low, cpu_dev)

    def stat_loss(shells_cpu):
        alm = jax.lax.map(lambda m: sht.map2alm(m, lmax, niter=0, nthreads=args.threads), shells_cpu.astype(jnp.float64))
        cl = jnp.maximum(sht.alm2cl(alm) - shot_cpu, 1e-18) @ bins_cpu.T
        low = shells_cpu[:, ring2nest_cpu].reshape(n_shells, -1, (nside // SKEW_NSIDE) ** 2).mean(axis=-1)
        s3 = jnp.mean(low**3, axis=-1) / jnp.mean(low**2, axis=-1) ** 1.5
        l_cl = jnp.mean(jnp.log(cl[use] / ref_binned_cpu[use]) ** 2, axis=-1)
        l_s3 = (s3[use] / ref_s3_cpu[use] - 1.0) ** 2
        return jnp.sum(l_cl + l_s3), (cl, s3)

    stat_val_and_grad = jax.jit(jax.value_and_grad(stat_loss, has_aux=True), backend="cpu")

    @jax.jit
    def run_shells(theta):
        pgd = nbody.Pgd(alpha=jnp.exp(theta[0]), mu=theta[1], k_l=jnp.exp(theta[2]), k_s=jnp.exp(theta[3]))
        return shells_fn(latents, pgd)

    @jax.jit
    def grad_shells(theta, g_shells):
        def f(th):
            pgd = nbody.Pgd(alpha=jnp.exp(th[0]), mu=th[1], k_l=jnp.exp(th[2]), k_s=jnp.exp(th[3]))
            return shells_fn(latents, pgd)
        _, vjp_f = jax.vjp(f, theta)
        return vjp_f(g_shells)[0]

    print(f"reference targets ready (nside={nside}, lmax_fit={lmax_fit}, dev={run_dev.platform}), peak RSS {_peak_gb():.1f} GB", flush=True)
    history = []

    def fun(theta):
        t0 = time.perf_counter()
        th_j = jnp.asarray(theta, dtype=jnp.float64)
        shells = jax.block_until_ready(run_shells(th_j))
        shells_cpu = jax.device_put(shells, cpu_dev)
        del shells
        (val, (cl, s3)), g_shells = stat_val_and_grad(shells_cpu)
        g = jax.block_until_ready(grad_shells(th_j, jax.device_put(g_shells.astype(jnp.float32), run_dev)))
        history.append(dict(theta=list(map(float, theta)), loss=float(val), grad=np.asarray(g).tolist(),
                            cl_ratio=(np.asarray(cl) / ref_binned).tolist(), s3_ratio=(np.asarray(s3) / ref["s3"]).tolist(),
                            seconds=time.perf_counter() - t0))
        print(f"loss {float(val):.5f} theta {np.round(theta, 4).tolist()} grad {np.round(np.asarray(g), 4).tolist()} "
              f"({history[-1]['seconds']:.1f} s, peak RSS {_peak_gb():.1f} GB)", flush=True)
        (WORK / "fit").mkdir(exist_ok=True)
        (WORK / "fit" / f"{args.fit_name}-history.json").write_text(json.dumps(history))
        return float(val), np.asarray(g, dtype=np.float64)

    k_l0 = max(0.3, 1.3 * args.k_l_min)
    theta0 = np.array([np.log(args.alpha0), 0.0, np.log(k_l0 * H), np.log(max(1.0, 2 * k_l0) * H)])
    bounds = [(np.log(1e-3), np.log(5.0)), (-3.0, 5.0), (np.log(args.k_l_min * H), np.log(1.5 * H)), (np.log(0.2 * H), np.log(6.0 * H))]
    res = scipy.optimize.minimize(fun, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=args.maxiter))
    best = min(history, key=lambda h: h["loss"])
    t = best["theta"]
    pgd = dict(alpha=float(np.exp(t[0])), mu=float(t[1]), k_l=float(np.exp(t[2])), k_s=float(np.exp(t[3])))
    record = dict(pgd=pgd, pgd_h_units=dict(k_l_h_mpc=pgd["k_l"] / H, k_s_h_mpc=pgd["k_s"] / H), loss=best["loss"],
                  loss_without_pgd=None, n_evaluations=len(history), message=str(res.message), n=args.n, box_mpc_h=args.box,
                  fit_nside=nside, fit_shells=n_shells, fit_lmax=lmax_fit,
                  mesh_factor=args.mesh_factor, shells_per_step=args.shells_per_step, realisation=args.realisation, seed=args.seed)
    (WORK / "fit" / f"{args.fit_name}.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


# ---------------------------------------------------------------------------
# Emulator on a periodic box
# ---------------------------------------------------------------------------


QUIJOTE = dict(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9624, sigma_8=0.834)


def _box_power(x: np.ndarray, box: float, n_mesh: int, k_edges: np.ndarray) -> np.ndarray:
    """Power spectrum (Mpc^3) of CIC-painted particles, deconvolved, shot noise subtracted."""
    import jax.numpy as jnp

    from narcissus.fields import nbody

    delta_k = np.asarray(nbody._density_k(jnp.asarray(x), n_mesh, box))
    kx, ky, kz = (np.asarray(a) for a in nbody._wavevectors(n_mesh, box, np.float64))
    cell = box / n_mesh
    w = (np.sinc(kx * cell / (2 * np.pi)) * np.sinc(ky * cell / (2 * np.pi)) * np.sinc(kz * cell / (2 * np.pi))) ** 2
    p = np.abs(delta_k / w) ** 2 * box**3 / n_mesh**6
    kk = np.sqrt(kx**2 + ky**2 + kz**2)
    mult = np.where(np.arange(kk.shape[-1]) == 0, 1, 2)[None, None, :] * np.ones_like(kk)
    mult[..., -1] = 1
    idx = np.digitize(kk.ravel(), k_edges) - 1
    ok = (idx >= 0) & (idx < len(k_edges) - 1)
    num = np.bincount(idx[ok], (p * mult).ravel()[ok], len(k_edges) - 1)
    den = np.bincount(idx[ok], mult.ravel()[ok], len(k_edges) - 1)
    return num / den - box**3 / x.shape[0]


def stage_emubox(args) -> None:
    """Emulator, PM (2x mesh; 4x does not fit in 4 GB) and 2LPT power at z = 0, 0.5, 1 on one box at the Quijote
    fiducial cosmology and particle spacing, against CAMB HMcode-2020 and halofit."""
    import camb
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    h = QUIJOTE["h"]
    pars = camb.set_params(H0=100 * h, ombh2=QUIJOTE["omega_b"] * h**2, omch2=(QUIJOTE["omega_m"] - QUIJOTE["omega_b"]) * h**2,
                           ns=QUIJOTE["n_s"], As=2e-9, mnu=0.0, num_massive_neutrinos=0, WantTransfer=True, kmax=50.0)
    pars.set_matter_power(redshifts=[1.0, 0.5, 0.0], kmax=50.0)
    res = camb.get_results(pars)
    s8 = res.get_sigma8_0()
    pars.InitPower.set_params(As=2e-9 * (QUIJOTE["sigma_8"] / s8) ** 2, ns=QUIJOTE["n_s"])
    out = {}
    for model in ("mead2020", "takahashi"):
        pars.NonLinearModel.set_params(halofit_version=model)
        pars.NonLinear = camb.model.NonLinear_both
        r = camb.get_results(pars)
        kh, zs, pk = r.get_matter_power_spectrum(minkh=1e-4, maxkh=20.0, npoints=400)
        out[model] = (kh, zs, pk)
    pars.NonLinear = camb.model.NonLinear_none
    kh, zs, pk_lin = camb.get_results(pars).get_matter_power_spectrum(minkh=1e-4, maxkh=50.0, npoints=600)

    cosmo = theory.Cosmology(omega_m=QUIJOTE["omega_m"], omega_b=QUIJOTE["omega_b"], h=h, n_s=QUIJOTE["n_s"],
                             sigma_8=QUIJOTE["sigma_8"], A_s=None, m_nu=0.0)
    box = args.box / h
    n = args.n
    k = kh * h
    pk0 = pk_lin[list(zs).index(0.0)] / h**3
    latents = jax.random.normal(jax.random.key(args.seed), (n,) * 3, dtype=jnp.float32)
    delta = jax.jit(lambda l: nbody.linear_field(l, box, jnp.asarray(k), jnp.asarray(pk0)))(latents)
    psi1, _ = nbody.lpt(delta, box)
    bg = nbody.background(cosmo)
    q = nbody._lattice(n, box, jnp.float32).reshape(-1, 3)
    k_edges = np.geomspace(2 * np.pi / box, np.pi * n / box, 40)
    result = dict(k_mpc=np.sqrt(k_edges[1:] * k_edges[:-1]).tolist(), box_mpc_h=args.box, n=n, seed=args.seed)
    for z in (0.0, 0.5, 1.0):
        a = 1.0 / (1.0 + z)
        rec = {}
        for model, (kh_nl, zs_nl, pk_nl) in out.items():
            rec[model] = np.interp(np.array(result["k_mpc"]) / h, kh_nl, pk_nl[list(zs_nl).index(z)] / h**3).tolist()
        emu = jax.jit(lambda p, d: nbody.emulator_displacement(p, cosmo.omega_m, d, box_size=box, h=h, tile=args.tile))
        t0 = time.perf_counter()
        psi = np.asarray(jax.block_until_ready(emu(psi1, bg.at(bg.d1, jnp.asarray(a)))))
        rec["emulator_seconds"] = time.perf_counter() - t0
        rec["emulator"] = _box_power(q + psi.reshape(-1, 3), box, 2 * n, k_edges).tolist()
        print(f"z = {z}: emulator {rec['emulator_seconds']:.0f} s, peak RSS {_peak_gb():.1f} GB", flush=True)
        for mf in (2,):
            x, _ = jax.jit(lambda d: nbody.pm_particles(cosmo, d, box_size=box, a_final=a, n_steps=args.steps, mesh_factor=mf))(delta)
            rec[f"pm{mf}"] = _box_power(np.asarray(x), box, 2 * n, k_edges).tolist()
        x, _ = jax.jit(lambda d: nbody.pm_particles(cosmo, d, box_size=box, a_final=a, n_steps=0))(delta)
        rec["lpt"] = _box_power(np.asarray(x), box, 2 * n, k_edges).tolist()
        result[f"z{z:g}"] = rec
        (ROOT / "validation" / "results" / "subgrid_emulator_box.json").write_text(json.dumps(result, indent=1))


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["truth", "window", "simulate", "fit", "compare", "emubox", "plot"])
    parser.add_argument("--name", default="pm")
    parser.add_argument("--model", choices=["pm", "pgd", "emulator"], default="pm")
    parser.add_argument("--realisation", default="r000")
    parser.add_argument("--n", type=int, default=256, help="particles per axis")
    parser.add_argument("--box", type=float, default=500.0, help="box side in Mpc/h")
    parser.add_argument("--steps-init", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10, help="PM steps in emubox")
    parser.add_argument("--shells-per-step", type=int, default=1)
    parser.add_argument("--mesh-factor", type=int, default=2)
    parser.add_argument("--n-blocks", type=int, default=8)
    parser.add_argument("--margin", type=float, default=64.0)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--n-shells", type=int, default=11, help="shells simulated: 11 reach the UNIONS-like source plane, 16 the Euclid-like one")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=2**21, help="particle images painted per chunk")
    parser.add_argument("--nside", type=int, default=NSIDE, help="painting resolution in window")
    parser.add_argument("--nside-paint", type=int, default=NSIDE, help="painting resolution in simulate")
    parser.add_argument("--fit-nside", type=int, default=FIT_NSIDE, help="painting resolution in fit")
    parser.add_argument("--fit-shells", type=int, default=FIT_SHELLS, help="number of shells in fit")
    parser.add_argument("--fit-lmax", type=int, default=FIT_ELL[1], help="max multipole in fit")
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--fit-name", default="pgd", help="PGD fit written by fit and read by simulate --model pgd")
    parser.add_argument("--k-l-min", type=float, default=0.02, help="lower bound on the PGD large-scale cut k_l in h/Mpc")
    parser.add_argument("--alpha0", type=float, default=0.3)
    parser.add_argument("--maxiter", type=int, default=25)
    args = parser.parse_args()
    if args.stage == "compare":
        vn.stage_compare(args)
        return
    stages = dict(truth=stage_truth, window=stage_window, simulate=stage_simulate, fit=stage_fit, emubox=stage_emubox)
    if args.stage == "plot":
        import plot_subgrid

        plot_subgrid.main()
        return
    stages[args.stage](args)


if __name__ == "__main__":
    main()
