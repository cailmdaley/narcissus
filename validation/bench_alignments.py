"""Wall time and peak memory of building NLA intrinsic-shear maps: narcissus, GLASS, BornRaytrace, UFalcon.

Problem: 40 matter shells at HEALPix nside = 1024 (lmax = 2047), 4 source bins; from
shell maps to one intrinsic-shear map per bin (convergence-like sum, then spin-2
Kaiser-Squires). Also the marginal cost of adding the intrinsic convergence rows to
narcissus's streaming Born pass, and the cost of a TATT draw. Each benchmark runs
in its own process (steady state after one warm-up call; peak RSS of that process).

Writes `validation/results/bench_alignments.json`.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import resource
import time

NSIDE = 1024
LMAX = 2 * NSIDE - 1
S = 40
B = 4
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
Z_EFF = [0.05 + 2.0 * i / S for i in range(S)]


def _weights():
    import numpy as np

    p = np.random.default_rng(0).uniform(0, 1, size=(B, S))
    return p / p.sum(1, keepdims=True)


def _inputs():
    import numpy as np

    npix = 12 * NSIDE**2
    delta = np.expm1(np.random.default_rng(1).normal(0.0, 0.3, size=(S, npix)) - 0.045)
    return delta, _weights()


def _timeit(fn, n=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


def bench_narcissus():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from narcissus.cosmology import theory
    from narcissus.fields import alignments, lensing

    p = _weights()
    cosmo = theory.Cosmology(omega_m=0.311, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None)
    f = alignments.nla_amplitude(cosmo, jnp.asarray(Z_EFF))
    # narcissus shells are JAX arrays; draw the same distribution in JAX rather than copying from NumPy
    d = jnp.expm1(0.3 * jax.random.normal(jax.random.key(0), (S, 12 * NSIDE**2)) - 0.045)
    conv = jax.jit(lambda d: alignments.intrinsic_convergence(d, f, weights=jnp.asarray(p)))

    def run():
        k = conv(d)
        return [jax.block_until_ready(lensing.kappa_to_shear(k[b], lmax=LMAX, niter=0, nthreads=NTHREADS)) for b in range(B)]

    return _timeit(run)


def bench_glass():
    import camb
    import glass
    import numpy as np
    from cosmology.compat.camb import Cosmology
    from glass.galaxies import _kappa_ia_nla

    pars = camb.set_params(H0=67.4, ombh2=0.0224, omch2=0.12, mnu=0.06)

    class C(Cosmology):
        def growth_factor(self, z):
            return 1.0 / (1.0 + np.asarray(z)) ** 0.6

    cosmo = C(camb.get_background(pars))
    delta, p = _inputs()

    def run():
        out = []
        for b in range(B):
            kappa = np.zeros(delta.shape[1])
            for s in range(S):
                kappa += p[b, s] * _kappa_ia_nla(delta[s], Z_EFF[s], 1.0, cosmo)
            out.append(glass.from_convergence(kappa, LMAX, shear=True))
        return out

    return _timeit(run)


def bench_bornraytrace():
    import numpy as np
    import scipy.integrate

    scipy.integrate.trapz = scipy.integrate.trapezoid  # BornRaytrace imports removed SciPy aliases
    scipy.integrate.simps = scipy.integrate.simpson
    from bornraytrace import intrinsic_alignments as ia
    from bornraytrace import lensing as brl

    delta, p = _inputs()

    def run():
        f = ia.F_nla(np.array(Z_EFF), 0.311, 1.0, 0.0138768)
        out = []
        for b in range(B):
            kappa = np.tensordot(p[b] * f, delta, axes=(0, 0))
            out.append(brl.kappa2shear(kappa, LMAX))
        return out

    return _timeit(run)


def bench_ufalcon():
    import healpy as hp
    import numpy as np
    from astropy.cosmology import FlatLambdaCDM
    from UFalcon import probe_weights

    delta, p = _inputs()
    cosmo = FlatLambdaCDM(H0=67.4, Om0=0.311)
    edges = [0.0] + [0.5 * (Z_EFF[i] + Z_EFF[i + 1]) for i in range(S - 1)] + [Z_EFF[-1] + 0.025]
    z = np.linspace(0, 2.2, 400)
    nzs = [np.exp(-0.5 * ((z - zc) / 0.15) ** 2) for zc in (0.4, 0.7, 1.0, 1.3)]

    n_w = 8  # UFalcon's nested quadrature is slow: time 8 (bin, shell) weights and scale to B * S
    t0 = time.perf_counter()
    w = probe_weights.Continuous_intrinsic_alignment(lambda x: np.interp(x, z, nzs[1]),
                                                     z_lim_low=0.0, z_lim_up=2.2, IA=1.0, eta=0.0, z_0=0.0)
    w_vals = [w(edges[s], edges[s + 1], cosmo) for s in range(S // 2, S // 2 + n_w)]
    t_weight = (time.perf_counter() - t0) / n_w
    weights = np.full((B, S), np.mean(w_vals))

    def run():
        out = []
        ell = np.arange(LMAX + 1)
        fl = np.zeros(LMAX + 1)
        fl[2:] = -np.sqrt((ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1)))
        for b in range(B):
            kappa = np.tensordot(weights[b], delta, axes=(0, 0))
            alm = hp.map2alm(kappa, lmax=LMAX, iter=0, use_pixel_weights=False)
            out.append(hp.alm2map_spin([hp.almxfl(alm, fl), np.zeros_like(alm)], NSIDE, 2, LMAX))
        return out

    return {"maps_s": _timeit(run, n=1), "weight_s_each": t_weight, "total_s": _timeit(run, n=1) + B * S * t_weight}



def bench_stream_marginal():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    from narcissus.fields import lensing, sht

    rng = np.random.default_rng(1)
    lmax = LMAX
    ell = np.arange(lmax + 1)
    cl = 1e-5 / (ell + 10.0) ** 1.5
    alms = jnp.asarray(np.stack([
        (rng.normal(size=sht.nalm(lmax)) + 1j * rng.normal(size=sht.nalm(lmax))) * np.sqrt(cl[sht.alm_ell_m(lmax)[0]] / 2)
        for _ in range(S)
    ]))
    var = jnp.full(S, float(np.sum((2 * ell + 1) * cl) / (4 * np.pi)))
    w = jnp.asarray(rng.uniform(0, 1e-2, size=(B, S)))
    times = {}
    for label, weights in (("lensing_only", w), ("lensing_plus_ia", jnp.concatenate([w, w]))):
        fn = jax.jit(lambda a, ww=weights: lensing.stream_born_convergence(a, var, ww, nside=NSIDE, nthreads=NTHREADS))
        times[label] = _timeit(lambda: jax.block_until_ready(fn(alms)), n=2)
    return times


def bench_tatt():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    from narcissus.fields import alignments, sht

    rng = np.random.default_rng(2)
    lmax = LMAX
    nl = lmax + 1
    ell = np.arange(nl)
    base = np.zeros((S, S, nl))
    for s in range(S):
        base[s, s] = 1.0 / (ell + 10.0) ** 1.2
        if s + 1 < S:
            base[s, s + 1] = base[s + 1, s] = 0.25 / (ell + 10.0) ** 1.2
    cls = jnp.asarray(base * 1e-4)
    basis = {name: jnp.asarray(base * (0.1 if name.startswith("delta") else 1.0)) for name in alignments._TATT_BASIS}
    d = jnp.asarray((rng.normal(size=(S, sht.nalm(lmax))) + 0j) * 1e-3)
    c = jnp.full(S, -0.01)
    p = jnp.asarray(rng.uniform(0, 1, (B, S)))
    z = jax.random.normal(jax.random.key(0), (2, S, nl * nl))
    fn = jax.jit(lambda d, z: alignments.tatt_intrinsic_shear_alm(d, cls, basis, c, c, -c, z, weights=p))
    return _timeit(lambda: jax.block_until_ready(fn(d, z)))


def _child(name, q):
    if name in ("bench_narcissus", "bench_stream_marginal", "bench_tatt"):
        # JAX's LAPACK calls under jit stall when OpenMP spawns a full team per call; ducc0 takes nthreads
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["DUCC0_NUM_THREADS"] = str(NTHREADS)  # ducc0 otherwise sizes its pool from OMP_NUM_THREADS
    try:
        out = globals()[name]()
    except Exception as err:  # report the failure instead of leaving the parent waiting
        q.put((repr(err), None))
        raise
    q.put((out, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2))


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    results = {"problem": f"{S} shells, nside {NSIDE}, lmax {LMAX}, {B} bins, {NTHREADS} threads"}
    for name in ("bench_narcissus", "bench_glass", "bench_bornraytrace", "bench_ufalcon",
                 "bench_stream_marginal", "bench_tatt"):
        q = ctx.Queue()
        proc = ctx.Process(target=_child, args=(name, q))
        proc.start()
        t, rss = q.get(timeout=1800)
        proc.join()
        results[name] = {"wall_s": t, "peak_rss_gb": rss}
        print(name, results[name], flush=True)
    with open("validation/results/bench_alignments.json", "w") as f:
        json.dump(results, f, indent=1)
