"""Benchmark `narcissus.fields.nbody` particle-mesh boxes against JaxPM and pmwd on one GPU.

Every code evolves the same 2LPT initial conditions (the same white noise through the
same linear power spectrum, the Takahashi et al. 2017 WMAP9 cosmology) from `a = 0.1`
to `a = 1` in `--steps` steps uniform in `a`, in a box of `--box` Mpc/h with `--n`^3
particles and a force mesh `--mesh` times finer per axis. The script times the forward
model and, with `--grad`, the gradient of a scalar of the final density field with
respect to the white noise, both after compilation; it records the device's peak
memory and writes the final cloud-in-cell density on an `n^3` mesh for the accuracy
comparison (`compare` stage, CPU). Outputs go under the working directory named by the
environment variable `NBODY_WORK`, shared with `validate_nbody.py`.

  python validation/bench_nbody.py run --code narcissus --n 256 --mesh 2 --steps 10
  python validation/bench_nbody.py compare --runs <name> ... --reference <name>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ["NBODY_WORK"])  # working directory shared with validate_nbody.py
WORK = ROOT / "bench"
H = 0.7
OMEGA_M, OMEGA_B, N_S, SIGMA_8 = 0.279, 0.046, 0.97, 0.82
A_INIT = 0.1


def linear_pk_mpc() -> tuple[np.ndarray, np.ndarray]:
    k, pk = np.loadtxt(ROOT / "takahashi" / "linear_matter_pk.txt", unpack=True)
    return k * H, pk / H**3


def cic_density(x: "jax.Array", n: int, box: float) -> "jax.Array":
    """Cloud-in-cell density contrast of positions `(N, 3)` (box units) on an `n^3` mesh."""
    import jax.numpy as jnp

    from narcissus.fields import nbody

    counts = nbody._cic_paint(jnp.mod(x, box), jnp.ones(x.shape[:1], x.dtype), n, box / n)
    return counts.reshape(n, n, n) * (n**3 / x.shape[0]) - 1.0


def build(code: str, n: int, mesh: int, steps: int, box_mpc_h: float):
    """Return `simulate(delta_lin) -> positions (N, 3)` in Mpc/h for one code."""
    import jax
    import jax.numpy as jnp

    if code == "narcissus":
        from narcissus.cosmology import theory
        from narcissus.fields import nbody

        cosmo = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, sigma_8=SIGMA_8, A_s=None, m_nu=0.0)

        def simulate(delta):
            x, _ = nbody.pm_particles(cosmo, delta, box_size=box_mpc_h / H, a_init=A_INIT, n_steps=steps, mesh_factor=mesh)
            return x * H

        return simulate

    if code == "jaxpm":
        import jax_cosmo as jc
        from diffrax import (
            ConstantStepSize,
            ODETerm,
            SaveAt,
            SemiImplicitEuler,
            diffeqsolve,
        )
        from jaxpm.ode import symplectic_fpm_ode
        from jaxpm.pm import lpt

        if mesh != 1:
            raise ValueError("JaxPM ties the force mesh to the particle grid")
        cosmo = jc.Cosmology(
            Omega_c=OMEGA_M - OMEGA_B, Omega_b=OMEGA_B, h=H, n_s=N_S, sigma8=SIGMA_8, Omega_k=0.0, w0=-1.0, wa=0.0
        )
        mesh_shape = (n, n, n)
        dt0 = (1.0 - A_INIT) / steps

        def simulate(delta):
            dx, p, _ = lpt(cosmo, delta, a=A_INIT, order=2)
            drift, kick, first_kick = symplectic_fpm_ode(mesh_shape, dt0, cosmo, initial_particles="uniform")
            p = p + dt0 * first_kick(A_INIT, dx, cosmo)
            sol = diffeqsolve(
                (ODETerm(drift), ODETerm(kick)),
                SemiImplicitEuler(),
                t0=A_INIT,
                t1=1.0,
                dt0=dt0,
                y0=(dx, p),
                args=cosmo,
                saveat=SaveAt(t1=True),
                stepsize_controller=ConstantStepSize(),
                max_steps=steps + 2,
            )
            g = jnp.arange(n, dtype=delta.dtype)
            q = jnp.stack(jnp.meshgrid(g, g, g, indexing="ij"), axis=-1)
            return ((q + sol.ys[0][-1]) * (box_mpc_h / n)).reshape(-1, 3)

        return simulate

    if code == "pmwd":
        from pmwd import Configuration, Cosmology, boltzmann, growth, lpt
        from pmwd import nbody as pmwd_nbody

        conf = Configuration(
            box_mpc_h / n,
            (n, n, n),
            mesh_shape=mesh,
            a_start=A_INIT,
            a_stop=1.0,
            a_nbody_maxstep=(1.0 - A_INIT) / steps * (1 + 1e-9),
            lpt_order=2,
        )
        cosmo = boltzmann(Cosmology.from_sigma8(conf, SIGMA_8, n_s=N_S, Omega_m=OMEGA_M, Omega_b=OMEGA_B, h=H), conf)

        # pmwd's growth is normalised to D = a in matter domination, and its LPT takes
        # modes at unit growth.
        growth_today = growth(1.0, cosmo, conf)

        def simulate(delta):
            modes = jnp.fft.rfftn(delta) * conf.ptcl_cell_vol / growth_today
            ptcl, obsvbl = lpt(modes, cosmo, conf)
            ptcl, _ = pmwd_nbody(ptcl, obsvbl, cosmo, conf)
            return ptcl.pos(dtype=delta.dtype).reshape(-1, 3)

        return simulate

    if code in ("discodj", "discodj-fastpm"):
        from discodj import DiscoDJ

        cosmo = dict(Omega_c=OMEGA_M - OMEGA_B, Omega_b=OMEGA_B, h=H, sigma8=SIGMA_8, n_s=N_S, Omega_k=0.0, w0=-1.0, wa=0.0)
        dj = DiscoDJ(dim=3, res=n, boxsize=box_mpc_h, cosmo=cosmo).with_timetables()
        stepper = "bullfrog" if code == "discodj" else "fastpm"

        def simulate(delta):
            sim = dj.with_external_ics(delta=delta).with_lpt(n_order=2)
            x, _, _ = sim.run_nbody(a_ini=A_INIT, a_end=1.0, n_steps=steps, res_pm=mesh * n, stepper=stepper,
                                    time_var="D" if code == "discodj" else "a")
            return x.reshape(-1, 3)

        return simulate

    raise ValueError(code)


def stage_run(args) -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    k, pk = linear_pk_mpc()
    box = args.box / H
    latents = jax.random.normal(jax.random.key(args.seed), (args.n,) * 3, dtype=jnp.float32)
    simulate = None if args.lightcone else build(args.code, args.n, args.mesh, args.steps, args.box)

    def density(lat):
        delta = nbody.linear_field(lat, box, jnp.asarray(k), jnp.asarray(pk))
        if args.lightcone:
            return nbody.pm_shells(
                theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, sigma_8=SIGMA_8, A_s=None, m_nu=0.0),
                delta, box_size=box, chi_edges=np.arange(21) * 150.0 / H, nside=args.nside, mesh_factor=args.mesh,
            )
        return cic_density(simulate(delta), args.n, args.box)

    out_shape = (20, 12 * args.nside**2) if args.lightcone else (args.n,) * 3
    weights = jax.random.normal(jax.random.key(args.seed + 1), out_shape, dtype=jnp.float32)
    fn = jax.jit(jax.grad(lambda lat: jnp.sum(weights * density(lat)))) if args.grad else jax.jit(density)
    times = []
    for _ in range(args.repeats + 1):
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn(latents))
        times.append(time.perf_counter() - t0)
    stats = jax.devices()[0].memory_stats() or {}
    name = f"{args.code}-n{args.n}-m{args.mesh}-s{args.steps}" + ("-grad" if args.grad else "")
    if args.lightcone:
        name = f"lightcone-{args.code}-n{args.n}-m{args.mesh}-nside{args.nside}" + ("-grad" if args.grad else "")
    record = dict(
        code=args.code,
        n=args.n,
        mesh=args.mesh,
        steps=args.steps,
        box_mpc_h=args.box,
        grad=args.grad,
        lightcone=args.lightcone,
        nside=args.nside if args.lightcone else None,
        first_call_s=times[0],
        steady_s=float(np.median(times[1:])),
        peak_bytes=stats.get("peak_bytes_in_use"),
        device=jax.devices()[0].device_kind,
        version=_version(args.code),
    )
    print(json.dumps(record), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.json").write_text(json.dumps(record, indent=1))
    if not args.grad and not args.lightcone:
        np.save(WORK / f"{name}_density.npy", np.asarray(out, dtype=np.float32))


def _version(code: str) -> str:
    from importlib.metadata import version

    if code.startswith("discodj"):
        return "discodj " + version("discodj")
    return {"narcissus": "beyond-lognormal", "jaxpm": version("jaxpm"), "pmwd": version("pmwd")}[code]


def power(delta: np.ndarray, box: float, other: np.ndarray | None = None, n_bins: int = 40):
    """Binned (cross-)power spectrum of `n^3` fields in a box of side `box`."""
    n = delta.shape[0]
    fa = np.fft.rfftn(delta)
    fb = fa if other is None else np.fft.rfftn(other)
    kf = 2 * np.pi / box
    kx = np.fft.fftfreq(n, 1 / n) * kf
    kz = np.fft.rfftfreq(n, 1 / n) * kf
    kk = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    weight = np.full(kk.shape, 2.0)
    weight[..., 0] = 1.0
    if n % 2 == 0:
        weight[..., -1] = 1.0
    edges = np.geomspace(kf, kf * n / 2, n_bins + 1)
    idx = np.digitize(kk, edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    cross = np.real(fa * np.conj(fb)) * (box / n) ** 6 / box**3
    norm = np.maximum(np.bincount(idx[ok], weight[ok], n_bins), 1)
    p = np.bincount(idx[ok], (weight * cross)[ok], n_bins) / norm
    kmean = np.bincount(idx[ok], (weight * kk)[ok], n_bins) / norm
    return kmean, p


def stage_compare(args) -> None:
    ref = np.load(WORK / f"{args.reference}_density.npy")
    k, p_ref = power(ref, args.box)
    path = WORK / f"compare_{args.reference}.json"
    out = json.loads(path.read_text()) if path.exists() else {"k_h_mpc": k.tolist(), "reference": args.reference, "runs": {}}
    for name in args.runs:
        d = np.load(WORK / f"{name}_density.npy")
        _, p = power(d, args.box)
        _, x = power(d, args.box, ref)
        out["runs"][name] = dict(ratio=(p / p_ref).tolist(), r=(x / np.sqrt(p * p_ref)).tolist())
        print(name, "P/Pref at k~0.1,0.5,1 h/Mpc:", [round(float(np.interp(kk, k, p / p_ref)), 4) for kk in (0.1, 0.5, 1.0)])
    path.write_text(json.dumps(out))


def stage_lognormal(args) -> None:
    """Time narcissus' and GLASS's lognormal shells on the reference spectra (20 shells, CPU)."""
    import glass
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import lognormal, nbody, sht

    nside, lmax, ncorr = 1024, 2048, 3
    cls = np.load(ROOT / "truth" / "takahashi_r000_cls_nside1024.npy")
    cls[:, :, :2] = 0.0
    n_shells = cls.shape[0]
    cosmo = theory.Cosmology(omega_m=OMEGA_M, omega_b=OMEGA_B, h=H, n_s=N_S, sigma_8=SIGMA_8, A_s=None, m_nu=0.0)
    windows = nbody.shell_windows(cosmo, np.arange(n_shells + 1) * 150.0 / H)
    shells = [glass.RadialWindow(np.asarray(w.za), np.asarray(w.wa), w.zeff) for w in windows]
    rows = []

    t0 = time.perf_counter()
    gls = lognormal.solve_gaussian_spectra(cls, ncorr=ncorr, ncorr_full_below_ell=50, nthreads=args.threads)
    gls, _ = lognormal.ensure_positive_definite(gls)
    jax.block_until_ready(gls)
    rows.append(("narcissus", "solve", time.perf_counter() - t0))
    variances = lognormal.cl2var(jax.numpy.diagonal(gls, axis1=0, axis2=1).T)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    for rep in range(2):
        latents = jax.random.normal(jax.random.key(rep), (n_shells, n_real))
        t0 = time.perf_counter()
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=50)
        jax.block_until_ready(lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax, nthreads=args.threads))
        rows.append(("narcissus", "generate", time.perf_counter() - t0))
        print(rows[-1], flush=True)

    fields = glass.lognormal_fields(shells)
    cls_glass = [cls[i, j] if i - j <= ncorr else np.array([]) for i in range(n_shells) for j in range(i, -1, -1)]
    t0 = time.perf_counter()
    gls_glass = glass.solve_gaussian_spectra(fields, cls_glass)
    rows.append(("glass", "solve", time.perf_counter() - t0))
    try:
        list(glass.generate(fields, gls_glass, nside, ncorr=ncorr, rng=np.random.default_rng(0)))
    except ValueError as err:
        print(f"GLASS cannot generate from its own solution: {err}", flush=True)
        rows.append(("glass", f"generate from its own solve fails: {err}", float("nan")))
    # Time GLASS generation on narcissus' Gaussian spectra, with the negative values that
    # GLASS rejects in the auto-spectra of the most nonlinear shells set to zero.
    gls_np = np.asarray(gls).copy()
    for i in range(n_shells):
        gls_np[i, i] = np.maximum(gls_np[i, i], 0.0)
    gls_glass = [gls_np[i, j] if i - j <= ncorr else np.array([]) for i in range(n_shells) for j in range(i, -1, -1)]
    try:
        for rep in range(2):
            t0 = time.perf_counter()
            list(glass.generate(fields, gls_glass, nside, ncorr=ncorr, rng=np.random.default_rng(rep)))
            rows.append(("glass", "generate", time.perf_counter() - t0))
    except ValueError as err:
        print(f"GLASS cannot generate from narcissus' Gaussian spectra either: {err}", flush=True)
        rows.append(("glass", f"generate from narcissus' Gaussian spectra fails: {err}", float("nan")))
    for row in rows:
        print(row, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "lognormal_timing.json").write_text(json.dumps([dict(code=c, part=p, seconds=t) for c, p, t in rows]))


def stage_rows(args) -> None:
    """Collect every measured row into `validation/results/landscape/beyond-lognormal.json`."""
    import glob
    import re

    gpu = "NVIDIA A100-SXM4-40GB (Narval GPU node), one device"
    rows = []

    def row(stage, code, version, problem, metric, value, units, hardware, command, note=""):
        value = None if isinstance(value, float) and not np.isfinite(value) else value
        rows.append(dict(stage=stage, code=code, version=version, problem=problem, metric=metric, value=value,
                         units=units, hardware=hardware, command=command, note=note))

    for f in sorted(glob.glob(str(WORK / "*.json"))):
        if "compare" in f or "lognormal_timing" in f:
            continue
        d = json.loads(Path(f).read_text())
        if d.get("lightcone"):
            problem = (f"lightcone: {d['n']}^3 particles, {d['box_mpc_h']:g} Mpc/h box tiled, 2LPT at a = 0.1 + 24 PM steps, "
                       f"20 shells of 150 Mpc/h to z = 1.42, HEALPix nside {d['nside']}, mesh {d['mesh']}x")
            command = f"validation/slurm/run.sh python validation/bench_nbody.py run --lightcone --box {d['box_mpc_h']:g} --code {d['code']} --n {d['n']} --mesh {d['mesh']} --nside {d['nside']}" + (" --grad" if d["grad"] else "")
        else:
            problem = f"box: {d['n']}^3 particles, {d['box_mpc_h']:g} Mpc/h, 2LPT at a = 0.1 + {d['steps']} PM steps to a = 1, mesh {d['mesh']}x"
            command = f"validation/slurm/run.sh python validation/bench_nbody.py run --box {d['box_mpc_h']:g} --code {d['code']} --n {d['n']} --mesh {d['mesh']} --steps {d['steps']}" + (" --grad" if d["grad"] else "")
        what = "gradient of a scalar of the output with respect to the white noise" if d["grad"] else "forward"
        row("lightcone" if d.get("lightcone") else "box", d["code"], d["version"], problem, f"wall time, {what}, steady state", d["steady_s"], "s", gpu, command)
        row("lightcone" if d.get("lightcone") else "box", d["code"], d["version"], problem, f"peak device memory, {what}", d["peak_bytes"] / 2**30, "GiB", gpu, command)
        row("lightcone" if d.get("lightcone") else "box", d["code"], d["version"], problem, f"wall time, {what}, first call with compilation", d["first_call_s"], "s", gpu, command)

    for f in sorted(glob.glob(str(WORK / "compare_*.json"))):
        d = json.loads(Path(f).read_text())
        k = np.asarray(d["k_h_mpc"])
        for name, r in d["runs"].items():
            code = name.split("-")[0]
            for kk in (0.3, 1.0):
                row("box", code, "", f"box {name}: same white noise and linear field as the reference {d['reference']}",
                    f"P(k) / P_reference at k = {kk} h/Mpc", float(np.interp(kk, k, r["ratio"])), "ratio", gpu,
                    f"validation/slurm/run.sh python validation/bench_nbody.py compare --box 500 --reference {d['reference']} --runs {name}",
                    "reference: narcissus with 100 steps and a 2x mesh; pmwd with the same settings agrees to the listed ratio")

    for f in sorted(glob.glob(str(ROOT / "models" / "*_timing.json"))):
        d = json.loads(Path(f).read_text())
        if d["name"].endswith("test"):
            continue
        code = "jax-fli" if d["model"] == "jaxfli" else "narcissus"
        steps = "2LPT only" if d["model"] == "lpt" else f"2LPT at a = 0.1 + {d['steps_init']} + {20 // d['shells_per_step']} PM steps"
        mesh = "mesh = particle grid" if d["model"] == "jaxfli" else f"mesh {d['mesh_factor']}x"
        problem = (f"lightcone: {d['n']}^3 particles, {d['box_mpc_h']:g} Mpc/h box, {steps}, {mesh}, "
                   f"20 shells of 150 Mpc/h to z = 1.42, painted at nside {d['nside_paint']}")
        command = f"validation/slurm/run.sh python validation/validate_nbody.py simulate --name {d['name']} --model {d['model']} --n {d['n']} --box {d['box_mpc_h']:g}"
        row("lightcone", code, "jax-fli ce8ad29" if code == "jax-fli" else "beyond-lognormal", problem, "wall time, forward, steady state", d["steady_s"], "s", gpu, command)
        if d["peak_bytes"]:
            row("lightcone", code, "jax-fli ce8ad29" if code == "jax-fli" else "beyond-lognormal", problem, "peak device memory, forward", d["peak_bytes"] / 2**30, "GiB", gpu, command)

    val = json.loads((ROOT / "validation" / "results" / "nbody_validation.json").read_text())
    for name, e in val["models"].items():
        code = "jax-fli" if name.startswith("jaxfli") else "narcissus"
        for survey, k in e["kappa"].items():
            problem = f"lightcone {name} ({e['label']}) against Takahashi et al. (2017), Born convergence at the {survey} source plane"
            command = f"validation/slurm/run.sh python validation/validate_nbody.py compare --name {name}; python validation/plot_nbody.py"
            ell = np.asarray(val["ell"])
            for target in (455, 911):
                i = int(np.argmin(np.abs(ell - target)))
                row("accuracy", code, "", problem, f"convergence power / reference at ell = {int(ell[i])}", k["cl_ratio"][i], "ratio", gpu, command)
            for key in ("2arcmin", "5arcmin", "10arcmin"):
                m = k["maps"][key]
                row("accuracy", code, "", problem, f"convergence skewness / reference, {key} smoothing, noise-free", m["s3"] / m["s3_truth"], "ratio", gpu, command)
            row("accuracy", code, "", problem, "largest peak-count deviation, 5 arcmin with shape noise", k["maps"]["5arcmin+noise"]["peaks_dev_sigma_max"], "survey sigma", gpu, command)

    lt = ROOT / "bench" / "lognormal_timing.json"
    if lt.exists():
        for r in json.loads(lt.read_text()):
            row("lightcone", r["code"], "", "lognormal shells from the reference spectra: 20 shells, nside 1024, lmax 2048, ncorr 3",
                f"wall time, {r['part']}", r["seconds"], "s", "Narval CPU node, 8 threads", "validation/slurm/run.sh python validation/bench_nbody.py lognormal --threads 8")

    for line in (ROOT / "fastpm_runs").glob("run_*.out"):
        for m in re.finditer(r"n=(\d+) rep=2 wall_s=([0-9.]+)", line.read_text()):
            n = int(m.group(1))
            row("box", "FastPM", "fastpm (C) master", f"box: {n}^3 particles, 500 Mpc/h, 2LPT at a = 0.1 + 10 PM steps to a = 1, mesh 2x",
                "wall time, forward, including initial conditions and start-up", float(m.group(2)), "s",
                "Narval CPU node, 64 MPI ranks (AMD EPYC 7532)", "sbatch fastpm_runs/run.sh (box_n%d.lua)" % n,
                "different hardware from the GPU rows")
        steps = re.findall(r"\.(\d)\|[0-9:]+\|(\d+)K\|\d+\|(\d+)", line.read_text())
        for step, rss_k, ntasks in steps:
            if step in ("1", "3"):
                n = 256 if step == "1" else 512
                row("box", "FastPM", "fastpm (C) master", f"box: {n}^3 particles, 500 Mpc/h, 2LPT at a = 0.1 + 10 PM steps to a = 1, mesh 2x",
                    "peak memory, all ranks (ranks x largest rank resident set)", int(rss_k) * int(ntasks) / 2**20, "GiB",
                    "Narval CPU node, 64 MPI ranks (AMD EPYC 7532)", "sbatch fastpm_runs/run.sh (box_n%d.lua)" % n)
    out = ROOT / "validation" / "results" / "landscape" / "beyond-lognormal.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {len(rows)} rows to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["run", "compare", "lognormal", "rows"])
    parser.add_argument("--code", choices=["narcissus", "jaxpm", "pmwd", "discodj", "discodj-fastpm"], default="narcissus")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--mesh", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--box", type=float, default=500.0, help="box side in Mpc/h")
    parser.add_argument("--grad", action="store_true")
    parser.add_argument("--lightcone", action="store_true", help="time pm_shells (narcissus) on the 20 reference shells, box --box")
    parser.add_argument("--nside", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--reference", default="")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    parser_stages = {"run": stage_run, "compare": stage_compare, "lognormal": stage_lognormal, "rows": stage_rows}
    parser_stages[args.stage](args)


if __name__ == "__main__":
    main()
