"""Head-to-head: narcissus Born and ray tracing against other full-sky lensing codes on identical shells.

Problem: the first N shells of Takahashi et al. (2017) realisation r000 (150 Mpc/h, total-matter
overdensity), averaged to `--nside`, lensing a single source plane (`--zs`, default zs16 at
z = 1.033, 2400 Mpc/h). Every code gets the same shells and the same geometry; each run is a
fresh process (`--code`), so the peak resident memory is its own. Accuracy is measured against
the published GRayTrix ray-traced convergence of the same realisation, averaged to `--nside`.

Codes:
  narcissus_rt       narcissus.fields.raytrace.raytrace (off-grid ducc0 synthesis, parallel transport)
  dorian_nufft       Dorian (dorian-raytrace-mpi 0.2.1) raytrace, interp='nufft'
  dorian_bilinear    Dorian, interp='bilinear'
  narcissus_born     narcissus.fields.lensing.born_weights point weights (plane centres), summed
  narcissus_born_quad  narcissus 16-node quadrature weights over the shell cells
  glass_born         glass.MultiPlaneConvergence with the same planes
  bornraytrace       BornRaytrace (Jeffrey et al.) lensing.raytrace
  ufalcon            UFalcon 2.0 Dirac_lensing shell weights (exact shell integral)
  jaxfli_born_midpoint, jaxfli_born_gl
                     jax-fli Born core (`_born_core_impl`) with plane-centre and 16-node weights

Usage: python validation/bench_raytrace.py --code narcissus_rt [--nside 2048] [--zs 16]
Writes wall time and peak memory to $RAYTRACE_WORK/bench/<code>_nside<nside>_zs<zs>.json and the
convergence map beside it; `--summarise` scores every map against the published ray-traced map and
against narcissus ray tracing and writes validation/results/landscape/raytrace.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))
from validate_raytrace import (  # noqa: E402
    D_H,
    DCHI,
    OMEGA_M,
    WORK,
    geometry,
    read_raytraced,
    shell_redshifts,
    shells_memmap,
)

H = 0.7  # Takahashi et al. (2017) WMAP9 cosmology


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def load_shells(nside: int, n_used: int) -> np.ndarray:
    """First `n_used` shells averaged to `nside`, cached so that peak memory reflects the code, not the loader."""
    import healpy as hp

    cache = WORK / "bench" / f"shells_nside{nside}_n{n_used}.npy"
    if not cache.exists():
        shells = shells_memmap(0)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, np.stack([hp.ud_grade(np.asarray(shells[j]), nside) for j in range(n_used)]).astype(np.float32))
    return np.load(cache)


def run(code: str, nside: int, zs: int, nthreads: int) -> tuple[np.ndarray, float, str]:
    chi, z_eff, h_over_h0, w_lens, edges, _ = geometry(shell_redshifts(0))
    chi_s = zs * DCHI / D_H
    n_used = int(np.searchsorted(chi, chi_s))
    deltas = load_shells(nside, n_used)
    chi, z_eff, h_over_h0, w_lens, edges = chi[:n_used], z_eff[:n_used], h_over_h0[:n_used], w_lens[:n_used], edges[: n_used + 1]
    zz = np.linspace(0.0, 12.0, 200001)
    e = np.sqrt(OMEGA_M * (1.0 + zz) ** 3 + 1.0 - OMEGA_M)
    chi_z = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / e[1:] + 1.0 / e[:-1]) * np.diff(zz))])
    z_s = float(np.interp(chi_s, chi_z, zz))

    if code.startswith("narcissus"):
        import jax

        jax.config.update("jax_enable_x64", True)
        from narcissus.fields import lensing, raytrace

        deltas = jax.numpy.asarray(deltas)  # a JAX pipeline holds its shells as device arrays

        if code in ("narcissus_rt_grad", "narcissus_born_grad"):
            # Reverse mode: gradient of the summed squared convergence with respect to every shell pixel.
            src = np.array([chi_s])

            def loss(d):
                if code == "narcissus_rt_grad":
                    r = raytrace.raytrace(d, z_eff, w_lens, chi, h_over_h0, OMEGA_M, src, lmax=2 * nside,
                                          epsilon=1e-6, nthreads=nthreads)
                    return jax.numpy.sum(r.kappa[0].astype(np.float64) ** 2)
                w = lensing.born_weights(chi_s, z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=False)
                k = jax.numpy.tensordot(w.astype(np.float32), d, axes=1)
                k = sht.alm2map(lensing.kappa_to_alm(k, lmax=2 * nside, nthreads=nthreads), nside, lmax=2 * nside, nthreads=nthreads)
                return jax.numpy.sum(k.astype(np.float64) ** 2)

            from narcissus.fields import sht

            g = jax.grad(loss)
            jax.block_until_ready(g(deltas))
            t0 = time.perf_counter()
            grad = jax.block_until_ready(g(deltas))
            wall = time.perf_counter() - t0
            return np.asarray(grad[-1]), wall, "value_and_grad of sum(kappa^2) w.r.t. all shell pixels; steady state"
        if code == "narcissus_rt":
            def f():
                r = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, OMEGA_M, np.array([chi_s]),
                                      lmax=2 * nside, epsilon=1e-6, nthreads=nthreads)
                return np.asarray(r.kappa[0])
        else:
            quad = code == "narcissus_born_quad"

            @jax.jit
            def born(d):
                w = lensing.born_weights(chi_s, z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=quad,
                                         chi_edges=edges if quad else None)
                return jax.numpy.tensordot(w.astype(np.float32), d, axes=1)

            def f():
                return np.asarray(born(deltas))
        f()  # compile
        t0 = time.perf_counter()
        kappa = f()
        return kappa, time.perf_counter() - t0, "steady state after one warm-up call"

    if code.startswith("jaxfli"):
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax_cosmo as jc
        from jax_fli._src.lensing._born import _born_core_impl

        cosmo = jc.Cosmology(Omega_c=OMEGA_M - 0.046, Omega_b=0.046, h=H, n_s=0.97, sigma8=0.82,
                             Omega_k=0.0, w0=-1.0, wa=0.0)
        quadrature = {"jaxfli_born_midpoint": "midpoint", "jaxfli_born_gl": "gauss_legendre"}[code]
        r = jax.numpy.asarray(chi * D_H)
        a = jax.numpy.asarray(1.0 / (1.0 + z_eff))
        planes = jax.numpy.asarray(deltas)  # a JAX pipeline holds its shells as device arrays
        del deltas
        f = jax.jit(lambda d: _born_core_impl(cosmo, d, r, a, jax.numpy.asarray(z_s), DCHI, quadrature=quadrature))
        jax.block_until_ready(f(planes))
        t0 = time.perf_counter()
        kappa = jax.block_until_ready(f(planes))
        return np.asarray(kappa), time.perf_counter() - t0, f"jax-fli (git HEAD 2026-12) _born_core_impl, quadrature={quadrature!r}; steady state after one warm-up call"

    if code.startswith("dorian"):
        from functools import partial

        import dorian.constants as dc
        import dorian.raytracing
        from dorian.raytracing import raytrace as dorian_raytrace

        # Dorian calls ducc0.sht.synthesis_general without `epsilon`, which ducc0 0.42 requires;
        # supply the accuracy narcissus uses for float32 maps.
        dorian.raytracing.synthesis_general = partial(dorian.raytracing.synthesis_general, epsilon=1e-6)

        npix = 12 * nside**2
        # Dorian takes mass per pixel in 1e10 Msun/h; the mean density uses Dorian's own constants
        # so that its 4 pi G rho_m / c^2 equals 1.5 Omega_m H0^2 / c^2 exactly.
        h0_cgs = 100.0 * 1e5 / dc.Mpc2cm
        rho_m = OMEGA_M * 3.0 * h0_cgs**2 / (8.0 * np.pi * dc.G_cgs) * dc.Mpc2cm**3 / (1e10 * dc.M_sun_cgs)
        d_mid = chi * D_H
        mass = [(1.0 + deltas[j].astype(np.float64)) * rho_m * DCHI * d_mid[j] ** 2 * (4 * np.pi / npix)
                for j in range(n_used)]
        interp = code.split("_")[1]
        t0 = time.perf_counter()
        _, a_final, _, _ = dorian_raytrace(
            shells=mass, z_s=z_s, omega_m=OMEGA_M, omega_l=1 - OMEGA_M, nside=nside,
            shell_redshifts=list(z_eff), shell_distances=list(d_mid), interp=interp,
            lmax=2 * nside, parallel_transport=True, nthreads=nthreads,
        )
        kappa = 1.0 - 0.5 * (a_final[0, 0] + a_final[1, 1])
        return kappa, time.perf_counter() - t0, "dorian-raytrace-mpi 0.2.1, parallel_transport=True, epsilon=1e-6 supplied to synthesis_general; no compilation"

    if code == "glass_born":
        import camb
        import glass
        from cosmology.compat.camb import Cosmology

        pars = camb.set_params(H0=100 * H, ombh2=0.046 * H**2, omch2=(OMEGA_M - 0.046) * H**2, mnu=0.0,
                               num_massive_neutrinos=0, omk=0.0, ns=0.97, As=2.1e-9)
        cosmo = Cosmology(camb.get_background(pars))
        zz = np.linspace(0.0, 6.0, 60001)
        cz = np.asarray(cosmo.transverse_comoving_distance(zz)) / float(cosmo.hubble_distance)
        zb = np.interp(edges, cz, zz)
        windows = []
        for j in range(n_used):
            za = np.linspace(zb[j], zb[j + 1], 200)
            windows.append(glass.RadialWindow(za, 1.0 / np.asarray(cosmo.H_over_H0(za)), float(z_eff[j])))
        t0 = time.perf_counter()
        conv = glass.MultiPlaneConvergence(cosmo)
        for j in range(n_used):
            conv.add_window(deltas[j].astype(np.float64), windows[j])
        conv.add_plane(np.zeros(deltas.shape[1]), z_s)
        return conv.kappa, time.perf_counter() - t0, f"glass {glass.__version__}; windows uniform in comoving distance over each cell (point weights at z_eff)"

    if code == "bornraytrace":
        import scipy.integrate
        from astropy import units as u

        # BornRaytrace imports `trapz` and `simps`, which SciPy 1.14 removed; alias the replacements.
        scipy.integrate.trapz, scipy.integrate.simps = scipy.integrate.trapezoid, scipy.integrate.simpson
        from bornraytrace import lensing as brt

        a_centre = 1.0 / (1.0 + z_eff)
        edges_mpc = edges * D_H / H * u.Mpc
        t0 = time.perf_counter()
        kappa = brt.raytrace(100 * H * u.km / u.s / u.Mpc, OMEGA_M, deltas.T, a_centre, edges_mpc)
        return np.asarray(kappa), time.perf_counter() - t0, "BornRaytrace (git HEAD 2026-12) with scipy trapz/simps aliased; last shell edge at the source"

    if code == "ufalcon":
        from astropy.cosmology import FlatLambdaCDM
        from UFalcon import probe_weights

        cosmo = FlatLambdaCDM(H0=100 * H, Om0=OMEGA_M)
        zz = np.linspace(0.0, 6.0, 60001)
        cz = cosmo.comoving_distance(zz).value * H / D_H
        zb = np.interp(edges, cz, zz)
        t0 = time.perf_counter()
        wfun = probe_weights.Dirac_lensing(zb[-1])  # the source sits on the last cell edge
        kappa = np.zeros(deltas.shape[1])
        for j in range(n_used):
            chi_mid = np.interp(0.5 * (zb[j] + zb[j + 1]), zz, cz)
            kappa += 1.5 * OMEGA_M * wfun(zb[j], zb[j + 1], cosmo) * (edges[j + 1] - edges[j]) * chi_mid**2 * deltas[j]
        return kappa, time.perf_counter() - t0, "UFalcon 2.0.0 Dirac_lensing (shell integral); chi_mid at the redshift midpoint, as UFalcon normalises"

    raise ValueError(code)


VERSIONS = {
    "narcissus_rt": "narcissus (this branch)", "narcissus_born": "narcissus (this branch)",
    "narcissus_born_quad": "narcissus (this branch)", "narcissus_rt_grad": "narcissus (this branch)",
    "narcissus_born_grad": "narcissus (this branch)", "dorian_nufft": "dorian-raytrace-mpi 0.2.1",
    "dorian_bilinear": "dorian-raytrace-mpi 0.2.1", "glass_born": "glass 2026.5", "bornraytrace": "git HEAD (Dec 2026)",
    "ufalcon": "UFalcon 2.0.0", "jaxfli_born_midpoint": "git HEAD (Dec 2026)", "jaxfli_born_gl": "git HEAD (Dec 2026)",
}
BANDS = ((100, 1000), (1000, 2000), (2000, 3000))


def summarise(nside: int, zs: int) -> None:
    """Score every saved convergence map against the published map and against narcissus ray tracing."""
    import healpy as hp

    bench = WORK / "bench"
    lmax = 2 * nside
    ell = np.arange(lmax + 1)
    alm = lambda m: hp.map2alm(np.asarray(m, np.float64), lmax=lmax, iter=3)
    refs = {"takahashi": alm(hp.ud_grade(read_raytraced(0, zs)["kappa"].astype(np.float64), nside)),
            "narcissus_rt": alm(np.load(bench / f"narcissus_rt_nside{nside}_zs{zs}.npy"))}
    rows = []
    for path in sorted(bench.glob(f"*_nside*_zs*.json")):
        recs = json.loads(path.read_text())
        code = recs[0]["code"]
        for r in recs:
            r["version"] = VERSIONS.get(code, r["version"])
        rows.extend(recs)
        map_path = path.with_suffix(".npy")
        if f"_nside{nside}_" not in path.name or code.endswith("_grad") or not map_path.exists():
            continue
        a = alm(np.load(map_path))
        for ref_name, r in refs.items():
            if ref_name == code:
                continue
            for lo, hi in BANDS:
                sel = (ell >= lo) & (ell < hi)
                base = dict(recs[0], units="", note=f"against {ref_name}, band-averaged over l in [{lo}, {hi})")
                rows.append(dict(base, metric=f"cl_ratio_vs_{ref_name}_{lo}_{hi}",
                                 value=float(np.mean(hp.alm2cl(a)[sel] / hp.alm2cl(r)[sel]))))
                rows.append(dict(base, metric=f"residual_power_vs_{ref_name}_{lo}_{hi}",
                                 value=float(np.mean(hp.alm2cl(a - r)[sel] / hp.alm2cl(r)[sel]))))
    (ROOT / "validation" / "results" / "landscape").mkdir(parents=True, exist_ok=True)
    (ROOT / "validation" / "results" / "landscape" / "raytrace.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--code")
    p.add_argument("--nside", type=int, default=2048)
    p.add_argument("--zs", type=int, default=16)
    p.add_argument("--summarise", action="store_true")
    args = p.parse_args()
    if args.summarise:
        summarise(args.nside, args.zs)
        return
    nthreads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    kappa, wall, note = run(args.code, args.nside, args.zs, nthreads)
    out = WORK / "bench"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{args.code}_nside{args.nside}_zs{args.zs}.npy", np.asarray(kappa, np.float32))
    hardware = f"Narval {platform.node()}, {nthreads} CPU threads (AMD EPYC 7532)"
    command = f"sbatch --cpus-per-task={nthreads} validation/slurm/run.sh python validation/bench_raytrace.py --code {args.code} --nside {args.nside} --zs {args.zs}"
    problem = f"Takahashi r000, {args.zs} planes of 150 Mpc/h to zs{args.zs}, nside {args.nside}"
    base = dict(stage="lensing", code=args.code, version="", problem=problem, hardware=hardware, command=command, note=note)
    rows = [dict(base, metric="wall_time", value=wall, units="s"), dict(base, metric="peak_rss", value=_rss_gb(), units="GB")]
    (out / f"{args.code}_nside{args.nside}_zs{args.zs}.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
