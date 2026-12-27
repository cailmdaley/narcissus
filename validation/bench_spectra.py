"""Head-to-head benchmark of tomographic angular power spectrum codes on the N5K problem.

The problem is the LSST DESC N5K non-Limber challenge: 10 lens and 5 source bins, 103
multipoles from 2 to 2000, a tabulated nonlinear and linear power spectrum. Each code
computes the 120 spectra from the same inputs; accuracy is the challenge's spurious chi^2
against the brute-force benchmark. Run one code per process (``--code``), so peak memory is
that code's alone; ``bench_spectra.sh`` runs them all. Rows go to
``validation/results/landscape/spectra.json``.

    sbatch --account=<account> --cpus-per-task=1 --mem=8G --time=1:00:00 \\
        validation/slurm/run.sh python validation/bench_spectra.py --code narcissus
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_spectra import N5K_BIAS, n5k_inputs, spurious_chi2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "results" / "landscape" / "spectra.json"
PROBLEM = "N5K: 10 lens + 5 source bins, 103 ells in [2, 2000], tabulated P(k, z)"
N_REPEAT = 5


def hardware() -> str:
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), platform.processor())
    out = f"{cpu}, {os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())} cores"
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
        if gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
            out += f", GPU {gpu.splitlines()[0]}"
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    return out


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def timed(fn, n: int = N_REPEAT) -> tuple[float, float, object]:
    """First-call time, then the median of `n` steady-state calls."""
    t0 = time.perf_counter()
    out = fn()
    first = time.perf_counter() - t0
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return first, float(np.median(times)), out


def rows_for(code: str, version: str, timings: dict, chi2: float | None, note: str, problem: str = PROBLEM) -> list[dict]:
    hw = hardware()
    command = "python " + " ".join(sys.argv)
    base = dict(stage="spectra", code=code, version=version, problem=problem, hardware=hw, command=command, note=note)
    rows = [dict(base, metric=m, value=v, units=u) for m, (v, u) in timings.items()]
    if chi2 is not None:
        rows.append(dict(base, metric="n5k_spurious_chi2", value=chi2, units="dimensionless"))
    rows.append(dict(base, metric="peak_rss", value=peak_rss_mb(), units="MB"))
    return rows


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


def bench_narcissus(inp: dict, *, ell_limber: int) -> list[dict]:
    import jax
    import jax.numpy as jnp

    import narcissus
    from narcissus.cosmology import spectra

    jax.config.update("jax_enable_x64", True)
    device = jax.devices()[0].platform
    tracers = [spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS), spectra.WeakLensing(inp["z_sh"], inp["nz_sh"])]
    kw = dict(ell_limber=ell_limber or -1)

    f = jax.jit(lambda c, t: spectra.angular_cls(c, t, inp["ells"], inp["pk_nl"], **kw))
    first, steady, cl = timed(lambda: f(inp["cosmo"], tracers).block_until_ready())
    chi2 = float(spurious_chi2(np.asarray(cl), inp["bench"], inp["noise"], inp["nmodes"]).sum())

    # Jacobian with respect to the 10 lens biases and 15 per-bin redshift shifts
    def nuisance(params):
        bias, shifts = params[:10], params[10:]
        trs = [spectra.NumberCounts(jnp.asarray(inp["z_cl"]) + shifts[i], inp["nz_cl"][i : i + 1], bias=bias[i]) for i in range(10)]
        trs += [spectra.WeakLensing(jnp.asarray(inp["z_sh"]) + shifts[10 + i], inp["nz_sh"][i : i + 1]) for i in range(5)]
        return spectra.angular_cls(inp["cosmo"], trs, inp["ells"], inp["pk_nl"], **kw)

    jac = jax.jit(jax.jacfwd(nuisance))
    p0 = jnp.concatenate([jnp.asarray(N5K_BIAS), jnp.zeros(15)])
    jfirst, jsteady, _ = timed(lambda: jac(p0).block_until_ready(), n=3)
    label = f"non-Limber below ell {ell_limber}" if ell_limber else "Limber"
    note = f"{label}; {device}; jax {jax.__version__}; Jacobian over 10 biases and 15 redshift shifts by jax.jacfwd"
    timings = {
        "wall_time_data_vector": (steady, "s"),
        "wall_time_first_call": (first, "s"),
        "wall_time_jacobian_25_params": (jsteady, "s"),
    }
    print(f"narcissus ({label}, {device}): {steady * 1e3:.1f} ms, jacobian {jsteady:.2f} s, chi2 {chi2:.3f}", flush=True)
    return rows_for(f"narcissus ({label})", narcissus.__version__ if hasattr(narcissus, "__version__") else "spectra branch", timings, chi2, note)


def bench_ccl(inp: dict, *, method: str, l_limber: int = 400) -> list[dict]:
    import pyccl as ccl

    pk = inp["pk_table"]
    a = 1.0 / (1.0 + pk["z"][::-1])
    c = inp["cosmo"]
    cosmo = ccl.CosmologyCalculator(
        Omega_c=c.omega_m - c.omega_b, Omega_b=c.omega_b, h=c.h, n_s=c.n_s, A_s=c.A_s, w0=c.w0,
        pk_linear={"a": a, "k": pk["k"], "delta_matter:delta_matter": pk["pk_lin"][::-1]},
        pk_nonlin={"a": a, "k": pk["k"], "delta_matter:delta_matter": pk["pk_nl"][::-1]},
    )

    def run():
        tr = [ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(inp["z_cl"], n), bias=(inp["z_cl"], np.full(inp["z_cl"].size, b))) for n, b in zip(inp["nz_cl"], N5K_BIAS)]
        tr += [ccl.WeakLensingTracer(cosmo, dndz=(inp["z_sh"], n)) for n in inp["nz_sh"]]
        kw = dict(limber_integration_method="qag_quad") if method == "limber" else dict(l_limber=l_limber, non_limber_integration_method="FKEM")
        cl = np.zeros((15, 15, inp["ells"].size))
        for i in range(15):
            for j in range(i, 15):
                cl[i, j] = cl[j, i] = ccl.angular_cl(cosmo, tr[i], tr[j], inp["ells"], **kw)
        return cl

    first, steady, cl = timed(run, n=2)
    chi2 = float(spurious_chi2(cl, inp["bench"], inp["noise"], inp["nmodes"]).sum())
    label = "Limber" if method == "limber" else f"FKEM non-Limber below ell {l_limber}"
    print(f"CCL ({label}): {steady:.2f} s, chi2 {chi2:.3f}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "wall_time_jacobian_25_params": (51 * steady, "s")}
    note = f"{label}; tracers rebuilt each call (as in inference); Jacobian = 51 calls of central finite differences (not differentiable)"
    return rows_for(f"CCL ({label})", ccl.__version__, timings, chi2, note)


def bench_jax_cosmo(inp: dict) -> list[dict]:
    import jax
    import jax.numpy as jnp
    import jax_cosmo as jc

    jax.config.update("jax_enable_x64", True)
    h = inp["cosmo"].h

    # Feed jax-cosmo the N5K table (k in h/Mpc, P in (Mpc/h)^3) so only its projection is compared
    def table_power(cosmo, k, a, transfer_fn=None, nonlinear_fn=None):
        z = 1.0 / a - 1.0
        kk = jnp.atleast_1d(k) * h
        zz = jnp.broadcast_to(jnp.atleast_1d(z), kk.shape)
        p = jax.vmap(lambda kr, zr: inp["pk_nl"](None, kr[None], zr))(kk.reshape(-1), zz.reshape(-1)).reshape(kk.shape)
        return p * h**3

    jc.angular_cl.power.nonlinear_matter_power = table_power

    @jax.tree_util.register_pytree_node_class
    class TabNz(jc.redshift.redshift_distribution):
        def pz_fn(self, z):
            zg, n = self.params
            return jnp.interp(z, zg, n, left=0.0, right=0.0)

    c = inp["cosmo"]

    def model(params):
        # jax-cosmo caches background quantities on the cosmology object, so it is built per trace
        cosmo = jc.Cosmology(Omega_c=c.omega_m - c.omega_b, Omega_b=c.omega_b, h=c.h, n_s=c.n_s, sigma8=0.831, Omega_k=0.0, w0=-1.0, wa=0.0)
        bias, shifts = params[:10], params[10:]
        z_cl, z_sh = jnp.asarray(inp["z_cl"]), jnp.asarray(inp["z_sh"])
        probes = [
            jc.probes.NumberCounts([TabNz(z_cl + shifts[i], jnp.asarray(n), zmax=3.5)], jc.bias.constant_linear_bias(bias[i]))
            for i, n in enumerate(inp["nz_cl"])
        ]
        probes.append(jc.probes.WeakLensing([TabNz(z_sh + shifts[10 + i], jnp.asarray(n), zmax=3.5) for i, n in enumerate(inp["nz_sh"])]))
        return jc.angular_cl.angular_cl(cosmo, jnp.asarray(inp["ells"], dtype=float), probes)

    p0 = jnp.concatenate([jnp.asarray(N5K_BIAS), jnp.zeros(15)])
    f = jax.jit(model)
    first, steady, cl_flat = timed(lambda: f(p0).block_until_ready())
    cl_flat = np.asarray(cl_flat)
    cl = np.zeros((15, 15, inp["ells"].size))
    k = 0
    for i in range(15):
        for j in range(i, 15):
            cl[i, j] = cl[j, i] = cl_flat[k]
            k += 1
    chi2 = float(spurious_chi2(cl, inp["bench"], inp["noise"], inp["nmodes"]).sum())
    jac = jax.jit(jax.jacfwd(model))
    jfirst, jsteady, _ = timed(lambda: jac(p0).block_until_ready(), n=3)
    print(f"jax-cosmo: {steady:.3f} s, chi2 {chi2:.3f}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "wall_time_first_call": (first, "s"), "wall_time_jacobian_25_params": (jsteady, "s")}
    note = "Limber only; N5K power-spectrum table patched in for jax-cosmo's P(k); Jacobian by jax.jacfwd over 10 biases and 15 redshift shifts"
    return rows_for("jax-cosmo (Limber)", jc.__version__ if hasattr(jc, "__version__") else "0.1.0", timings, chi2, note)


def bench_pylevin(inp: dict, *, ell_max: int = 200) -> list[dict]:
    """Exact projection with Levin's method (pylevin) below `ell_max`, Limber above.

    The transfer functions `int dchi K(chi) sqrt(P(k, z(chi))) J_ell(k chi)` are integrated
    for every `k`, so the unequal-time power is the geometric mean of the full nonlinear
    spectrum, as in the N5K benchmark; the kernels are narcissus's, the Limber part too.
    """
    import jax
    import pylevin

    from narcissus.cosmology import spectra

    jax.config.update("jax_enable_x64", True)
    cosmo = inp["cosmo"]
    ells = inp["ells"]
    ell_nl = ells[ells <= ell_max]
    bg = spectra._background(cosmo, spectra._z_grid(4.0, 801, None))
    tracers = [spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS), spectra.WeakLensing(inp["z_sh"], inp["nz_sh"])]
    tables = spectra._kernel_tables(tracers, bg)
    chi = np.asarray(bg.chi)[1:]
    z = bg.z[1:]
    kern = np.concatenate([np.asarray(tables["density"])[:10, 1:], np.asarray(tables["shear"])[10:, 1:] / chi**2])
    k = np.geomspace(1e-4, 3.0, 300)
    sqrt_p = np.sqrt(np.asarray(inp["pk_nl"](None, k, z)))  # (n_z, n_k)
    integrand = (kern[:, :, None] * sqrt_p[None]).transpose(1, 0, 2).reshape(chi.size, -1)  # (n_chi, 15 * n_k)
    n_a, n_k, n_l = 15, k.size, ell_nl.size
    a_idx, l_idx, k_idx = np.meshgrid(np.arange(n_a), np.arange(n_l), np.arange(n_k), indexing="ij")
    var_k = k[k_idx.ravel()]
    var_l = ell_nl[l_idx.ravel()].astype(np.int64)
    var_int = (a_idx * n_k + k_idx).ravel().astype(np.int64)
    lo, hi = np.full(var_k.size, chi[0]), np.full(var_k.size, chi[-1])
    nthread = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    lev = pylevin.pylevin(0, chi, integrand, False, False, nthread, True)
    lev.set_levin(8, 32, 1e-4, False, False)
    limber = np.asarray(spectra.angular_cls(cosmo, tracers, ells, inp["pk_nl"], ell_limber=-1))
    shear_fac = np.sqrt(np.maximum((ell_nl + 2.0) * (ell_nl + 1.0) * ell_nl * (ell_nl - 1.0), 0.0))
    fac = np.where(np.arange(n_a)[:, None, None] < 10, 1.0, shear_fac[None, :, None] / k[None, None, :] ** 2)
    w = (2 / np.pi) * k**3 * np.gradient(np.log(k))

    def run():
        # a new cosmology changes the integrands; the stored quadrature rules are reused
        lev.update_integrand(chi, integrand, False, False)
        res = np.zeros(var_k.size)
        lev.levin_integrate_bessel_single(lo, hi, var_k, var_l, res, var_int)
        t = res.reshape(n_a, n_l, n_k) * fac
        cl = limber.copy()
        cl[..., : n_l] = np.einsum("alk,blk,k->abl", t, t, w)
        return cl

    first, steady, cl = timed(run, n=3)
    chi2 = float(spurious_chi2(cl, inp["bench"], inp["noise"], inp["nmodes"]).sum())
    print(f"pylevin: first {first:.2f} s, repeat {steady:.3f} s, chi2 {chi2:.3f}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "wall_time_first_call": (first, "s")}
    note = (
        f"exact projection of sqrt(P(k, z1) P(k, z2)) below ell {ell_max} ({var_k.size} Levin integrals, "
        "relative accuracy 1e-4), narcissus Limber above and narcissus kernels; repeat calls reuse the stored quadrature rules"
    )
    return rows_for(f"pylevin (non-Limber below ell {ell_max})", "2.1.1", timings, chi2, note)


def bench_limberjack(inp: dict) -> list[dict]:
    """LimberJack.jl (Julia, ForwardDiff), run through `bench_spectra_limberjack.jl`.

    Needs `julia` on PATH (or `$JULIA`) and a Julia project with LimberJack, NPZ and
    ForwardDiff (`$JULIA_PROJECT`).
    """
    out = Path(os.environ.get("SCRATCH_SPECTRA", ROOT / "validation" / "results")) / "limberjack_n5k.npz"
    julia = os.environ.get("JULIA", "julia")
    script = Path(__file__).resolve().parent / "bench_spectra_limberjack.jl"
    subprocess.run([julia, "--startup-file=no", str(script), os.environ["N5K_DIR"], str(out)], check=True)
    d = np.load(out)
    cl = d["cl"]
    chi2 = float(spurious_chi2(cl, inp["bench"], inp["noise"], inp["nmodes"]).sum())
    print(f"LimberJack: {float(d['t_run']):.3f} s, jacobian {float(d['t_jac']):.2f} s, chi2 {chi2:.3f}", flush=True)
    timings = {
        "wall_time_data_vector": (float(d["t_run"]), "s"),
        "wall_time_first_call": (float(d["t_first"]), "s"),
    }
    if np.isfinite(d["t_jac"]):
        timings["wall_time_jacobian_10_biases"] = (float(d["t_jac"]), "s")
    rows = rows_for("LimberJack.jl (Limber)", "0.1.6", timings, chi2,
                    "Limber only; Julia 1.10, N5K P(k) table interpolated linearly in (ln k, z); ForwardDiff Jacobian with respect to tracer parameters alone fails (LimberJack allocates its integrands with the cosmology's number type)")
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    for r in rows:
        if r["metric"] == "peak_rss":
            r["value"] = rss
    return rows


# ---------------------------------------------------------------------------
# Boltzmann-code source spectra: two Gaussian count bins with RSD and magnification
# ---------------------------------------------------------------------------

SOURCES = "2 Gaussian count bins (z = 0.3, 0.8) with RSD and magnification, ells 2-300, linear P, non-Limber"
SOURCES_COSMO = dict(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, sigma_8=None, w0=-1.0, m_nu=0.0)
SOURCES_BINS = dict(z=[0.3, 0.8], sigma=[0.05, 0.08], bias=[1.4, 1.8], s=[0.4, 0.6])
SOURCES_LMAX = 300
SOURCES_REF = Path(os.environ.get("SCRATCH_SPECTRA", ROOT / "validation" / "results")) / "camb_sources_reference.npz"


def _camb_sources(boost: float):
    import camb
    from camb.sources import GaussianSourceWindow

    c = SOURCES_COSMO
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * c["h"], ombh2=c["omega_b"] * c["h"] ** 2, omch2=(c["omega_m"] - c["omega_b"]) * c["h"] ** 2, mnu=0.0, omk=0.0)
    pars.InitPower.set_params(As=c["A_s"], ns=c["n_s"])
    pars.set_for_lmax(SOURCES_LMAX, lens_potential_accuracy=1)
    pars.Want_CMB = False
    pars.NonLinear = camb.model.NonLinear_none
    st = pars.SourceTerms
    st.counts_density, st.counts_redshift, st.counts_lensing = True, True, True
    st.counts_velocity = st.counts_radial = st.counts_timedelay = st.counts_ISW = st.counts_potential = False
    st.limber_windows = False
    b = SOURCES_BINS
    pars.SourceWindows = [
        GaussianSourceWindow(redshift=zz, source_type="counts", bias=bb, sigma=ss, dlog10Ndm=mm)
        for zz, ss, bb, mm in zip(b["z"], b["sigma"], b["bias"], b["s"])
    ]
    pars.Accuracy.AccuracyBoost = boost
    pars.Accuracy.lSampleBoost = boost
    pars.Accuracy.lAccuracyBoost = boost
    res = camb.get_results(pars)
    d = res.get_source_cls_dict(raw_cl=True)
    ells = np.arange(2, SOURCES_LMAX + 1)
    cl = np.array([[d[f"W{i + 1}xW{j + 1}"][2 : SOURCES_LMAX + 1] for j in range(2)] for i in range(2)])
    return ells, cl


def _sources_accuracy(cl: np.ndarray) -> float:
    ref = np.load(SOURCES_REF)["cl"]
    norm = np.sqrt(np.einsum("iil,jjl->ijl", ref, ref))
    return float(np.max(np.abs(cl - ref) / norm))


def bench_camb_sources(inp: dict) -> list[dict]:
    import camb

    ells, ref = _camb_sources(2.0)
    SOURCES_REF.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SOURCES_REF, ells=ells, cl=ref)
    first, steady, (_, cl) = timed(lambda: _camb_sources(1.0), n=2)
    acc = _sources_accuracy(cl)
    print(f"CAMB sources: {steady:.2f} s, max dev {acc:.2e}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "max_abs_diff_over_sqrt_auto_vs_camb_boost2": (acc, "dimensionless")}
    note = "CAMB line-of-sight counts sources (density, RSD, lensing magnification), AccuracyBoost 1, includes the Boltzmann solve"
    return rows_for("CAMB sources", camb.__version__, timings, None, note, problem=SOURCES)


def bench_class_sources(inp: dict) -> list[dict]:
    from classy import Class

    c, b = SOURCES_COSMO, SOURCES_BINS
    params = {
        "output": "nCl", "number_count_contributions": "density, rsd, lensing", "non_linear": "none",
        "selection": "gaussian", "selection_mean": ", ".join(map(str, b["z"])), "selection_width": ", ".join(map(str, b["sigma"])),
        "selection_bias": ", ".join(map(str, b["bias"])), "selection_magnification_bias": ", ".join(map(str, b["s"])),
        "non_diagonal": 1, "l_max_lss": SOURCES_LMAX, "l_switch_limber_for_nc_local_over_z": 10000.0, "l_switch_limber_for_nc_los_over_z": 10000.0,
        "h": c["h"], "omega_b": c["omega_b"] * c["h"] ** 2, "omega_cdm": (c["omega_m"] - c["omega_b"]) * c["h"] ** 2,
        "A_s": c["A_s"], "n_s": c["n_s"], "N_ur": 3.044, "N_ncdm": 0,
    }

    def run():
        m = Class()
        m.set(params)
        m.compute()
        d = m.density_cl(SOURCES_LMAX)
        out = np.array([[d["dd"][f"dens[{min(i, j) + 1}]-dens[{max(i, j) + 1}]"][2:] for j in range(2)] for i in range(2)])
        m.struct_cleanup()
        return out

    first, steady, cl = timed(run, n=2)
    acc = _sources_accuracy(cl)
    import classy

    print(f"CLASS sources: {steady:.2f} s, max dev {acc:.2e}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "max_abs_diff_over_sqrt_auto_vs_camb_boost2": (acc, "dimensionless")}
    note = "CLASS number counts (density, RSD, lensing), exact projection at all ells, includes the Boltzmann solve"
    return rows_for("CLASS sources", classy.__version__, timings, None, note, problem=SOURCES)


def bench_narcissus_sources(inp: dict) -> list[dict]:
    import camb
    import jax

    from narcissus.cosmology import spectra, theory

    jax.config.update("jax_enable_x64", True)
    c, b = SOURCES_COSMO, SOURCES_BINS
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * c["h"], ombh2=c["omega_b"] * c["h"] ** 2, omch2=(c["omega_m"] - c["omega_b"]) * c["h"] ** 2, mnu=0.0, omk=0.0)
    pars.InitPower.set_params(As=c["A_s"], ns=c["n_s"])
    pars.set_matter_power(redshifts=np.linspace(0, 4, 41)[::-1], kmax=50.0, nonlinear=False)
    kh, zs, p = camb.get_results(pars).get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    pk = theory.TabulatedPowerSpectrum(kh, zs, p)
    z = np.linspace(0, 2, 2001)
    nz = np.stack([np.exp(-0.5 * ((z - zz) / ss) ** 2) for zz, ss in zip(b["z"], b["sigma"])])
    tracers = [spectra.NumberCounts(z, nz, bias=np.array(b["bias"]), magnification_slope=np.array(b["s"]), rsd=True)]
    ells = np.arange(2, SOURCES_LMAX + 1)
    f = jax.jit(lambda cosmo, t: spectra.angular_cls(cosmo, t, ells, pk, pk_lin_fn=pk))
    first, steady, cl = timed(lambda: f(theory.Cosmology(**c), tracers).block_until_ready())
    acc = _sources_accuracy(np.asarray(cl))
    print(f"narcissus sources: {steady * 1e3:.1f} ms, max dev {acc:.2e}", flush=True)
    timings = {"wall_time_data_vector": (steady, "s"), "max_abs_diff_over_sqrt_auto_vs_camb_boost2": (acc, "dimensionless")}
    note = "narcissus.cosmology.spectra on CAMB's linear P(k, z) table (the Boltzmann solve is not timed); exact projection at all ells"
    return rows_for("narcissus", "spectra branch", timings, None, note, problem=SOURCES)


CODES = {
    "narcissus": lambda inp: bench_narcissus(inp, ell_limber=800),
    "narcissus-limber": lambda inp: bench_narcissus(inp, ell_limber=0),
    "ccl-limber": lambda inp: bench_ccl(inp, method="limber"),
    "ccl-fkem": lambda inp: bench_ccl(inp, method="fkem", l_limber=400),
    "ccl-fkem-200": lambda inp: bench_ccl(inp, method="fkem", l_limber=200),
    "jax-cosmo": bench_jax_cosmo,
    "pylevin": bench_pylevin,
    "camb-sources": bench_camb_sources,
    "class-sources": bench_class_sources,
    "narcissus-sources": bench_narcissus_sources,
    "limberjack": bench_limberjack,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--code", required=True, choices=list(CODES))
    args = parser.parse_args()
    rows = CODES[args.code](n5k_inputs())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(OUT.read_text()) if OUT.exists() else []
    keep = [r for r in existing if not (r["code"] == rows[0]["code"] and r["hardware"] == rows[0]["hardware"])]
    OUT.write_text(json.dumps(keep + rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
