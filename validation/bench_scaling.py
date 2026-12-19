"""Scaling and profiling benchmarks for narcissus (ducc0/JAX) vs GLASS (healpy/libsharp2).

Subcommands (each intended to run in a fresh subprocess for exact VmHWM peak RSS):
  raw              Single isolated SHT transform (healpy, ducc0, or narcissus/jaxbind)
  jaxbind_overhead Dissect jaxbind host-callback & array-copy overhead vs direct ducc0
  stages           Per-stage and end-to-end realization breakdown (GLASS or narcissus)
  grad             Forward and value_and_grad timing & peak RSS vs shell count / mode
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np


def _peak_rss_mb() -> float:
    """Return process peak RSS (VmHWM) in MiB from /proc/self/status."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cur_rss_mb() -> float:
    """Return current process RSS (VmRSS) in MiB from /proc/self/status."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return _peak_rss_mb()


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _nalm(lmax: int) -> int:
    return (lmax + 1) * (lmax + 2) // 2


def _make_shell_inputs(
    nside: int,
    lmax: int,
    n_shells: int,
    ncorr: int = 3,
    base_npz: str | None = None,
) -> dict:
    """Build realistic positive-definite shell C_ell and background arrays up to lmax."""
    import healpy as hp

    if base_npz is not None and Path(base_npz).exists() and n_shells == 5:
        d = np.load(base_npz)
        cls_base = d["cls_mat"]  # (5, 5, nl_base)
        nl_base = cls_base.shape[-1]
        z_eff = d["z_eff"].astype(np.float64)
        w_lens = d["w_lens"].astype(np.float64)
        chi = d["chi"].astype(np.float64)
        h_over_h0 = d["h_over_h0"].astype(np.float64)
        omega_m0 = float(d["omega_m0"])
        if lmax + 1 <= nl_base:
            cls_mat = cls_base[:, :, : lmax + 1].copy()
        else:
            # Smoothly extend each (i, j) spectrum with a power law (l / l0)^(-2.2)
            # preserving positive semi-definiteness at every ell.
            cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
            cls_mat[:, :, :nl_base] = cls_base
            l0 = nl_base - 1
            ell_ext = np.arange(nl_base, lmax + 1, dtype=np.float64)
            scale = (ell_ext / float(l0)) ** (-2.2)
            cls_mat[:, :, nl_base:] = cls_base[:, :, l0 : l0 + 1] * scale[None, None, :]
    else:
        # Analytic positive-definite cosmology-like shell spectra for arbitrary n_shells
        z_edges = np.linspace(0.05, 1.5, n_shells + 1)
        z_eff = 0.5 * (z_edges[:-1] + z_edges[1:])
        w_lens = np.diff(z_edges)
        omega_m0 = 0.315
        # Simple flat LCDM chi(z) and E(z)
        z_grid = np.linspace(0.0, 1.6, 2000)
        e_grid = np.sqrt(omega_m0 * (1.0 + z_grid) ** 3 + (1.0 - omega_m0))
        chi_grid = np.cumsum(np.concatenate([[0.0], 0.5 * (1.0 / e_grid[:-1] + 1.0 / e_grid[1:]) * np.diff(z_grid)]))
        chi = np.interp(z_eff, z_grid, chi_grid)
        h_over_h0 = np.sqrt(omega_m0 * (1.0 + z_eff) ** 3 + (1.0 - omega_m0))

        ell = np.arange(lmax + 1, dtype=np.float64)
        base_cl = np.where(ell >= 2, 1e-4 / (1.0 + (ell / 100.0) ** 2.2), 0.0)
        cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
        for i in range(n_shells):
            amp_i = 1.0 / (1.0 + z_eff[i])
            for j in range(max(0, i - ncorr), i + 1):
                amp_j = 1.0 / (1.0 + z_eff[j])
                corr = 0.5 ** abs(i - j)
                c_ij = corr * np.sqrt(amp_i * amp_j) * base_cl
                cls_mat[i, j] = c_ij
                cls_mat[j, i] = c_ij

    pw0, pw2 = hp.pixwin(nside, pol=True, lmax=lmax)
    pw_ratio = np.where(pw0 > 0, pw2 / pw0, 1.0).astype(np.float64)
    return {
        "cls_mat": cls_mat,
        "z_eff": z_eff,
        "w_lens": w_lens,
        "chi": chi,
        "h_over_h0": h_over_h0,
        "omega_m0": omega_m0,
        "ncorr": ncorr,
        "pw_ratio": pw_ratio,
    }


def _time_fn(fn, n_warmup: int, n_runs: int, sync=None) -> tuple[float, list[float]]:
    """Run warmup + timed repeats, returning (first_call_s, repeat_times_s)."""
    t0 = time.perf_counter()
    res = fn()
    if sync is not None:
        sync(res)
    first_s = time.perf_counter() - t0
    for _ in range(max(0, n_warmup - 1)):
        res = fn()
        if sync is not None:
            sync(res)
    times = []
    for _ in range(n_runs):
        ts = time.perf_counter()
        res = fn()
        if sync is not None:
            sync(res)
        times.append(time.perf_counter() - ts)
    return first_s, times


def cmd_raw(args: argparse.Namespace) -> dict:
    nside = args.nside
    lmax = args.lmax
    nthreads = args.nthreads
    op = args.op
    n_runs = args.nruns
    npix = 12 * nside * nside
    nalm = _nalm(lmax)

    rng = np.random.default_rng(42)
    rss_before = _cur_rss_mb()

    out = {
        "bench": "raw",
        "op": op,
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "status": "ok",
    }

    if op.startswith("hp_"):
        import healpy as hp

        if op == "hp_alm2map_s0":
            alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
            alm[: lmax + 1].imag = 0.0
            first_s, times = _time_fn(
                lambda: hp.alm2map(alm, nside, lmax=lmax, pol=False), 1, n_runs
            )
        elif op == "hp_alm2map_s2":
            alm_e = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
            alm_b = np.zeros_like(alm_e)
            alm_e[: lmax + 1].imag = 0.0
            first_s, times = _time_fn(
                lambda: hp.alm2map_spin([alm_e, alm_b], nside, 2, lmax), 1, n_runs
            )
        elif op == "hp_map2alm_s0_pix3":
            m = rng.standard_normal(npix).astype(np.float64)
            dp = os.environ.get("HEALPY_DATAPATH")
            try:
                first_s, times = _time_fn(
                    lambda: hp.map2alm(
                        m, lmax=lmax, pol=False, iter=3, use_pixel_weights=True, datapath=dp
                    ),
                    1,
                    n_runs,
                )
            except Exception as exc:
                out["status"] = "error"
                out["error"] = str(exc)
                return out
        elif op == "hp_map2alm_s0_ring3":
            m = rng.standard_normal(npix).astype(np.float64)
            first_s, times = _time_fn(
                lambda: hp.map2alm(m, lmax=lmax, pol=False, iter=3, use_weights=True),
                1,
                n_runs,
            )
        elif op == "hp_map2alm_s0_unif3":
            m = rng.standard_normal(npix).astype(np.float64)
            first_s, times = _time_fn(
                lambda: hp.map2alm(m, lmax=lmax, pol=False, iter=3, use_weights=False),
                1,
                n_runs,
            )
        elif op == "hp_map2alm_s0_unif0":
            m = rng.standard_normal(npix).astype(np.float64)
            first_s, times = _time_fn(
                lambda: hp.map2alm(m, lmax=lmax, pol=False, iter=0, use_weights=False),
                1,
                n_runs,
            )
        elif op == "hp_map2alm_s2":
            q = rng.standard_normal(npix).astype(np.float64)
            u = rng.standard_normal(npix).astype(np.float64)
            first_s, times = _time_fn(
                lambda: hp.map2alm_spin([q, u], 2, lmax=lmax), 1, n_runs
            )
        else:
            raise ValueError(f"Unknown op: {op}")

        out["first_s"] = first_s
        out["mean_s"] = float(np.mean(times))
        out["min_s"] = float(np.min(times))
        out["std_s"] = float(np.std(times))
        out["times_s"] = times
        out["rss_before_mb"] = rss_before
        out["peak_rss_mb"] = _peak_rss_mb()
        return out

    if op.startswith("ducc_"):
        import ducc0

        hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
        geom = dict(
            theta=hpx["theta"],
            phi0=hpx["phi0"],
            nphi=hpx["nphi"],
            ringstart=hpx["ringstart"],
            lmax=lmax,
            mmax=lmax,
            nthreads=nthreads,
        )
        if op == "ducc_syn_s0":
            alm = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(
                np.complex128
            )
            alm[:, : lmax + 1].imag = 0.0
            first_s, times = _time_fn(
                lambda: ducc0.sht.synthesis(alm=alm, spin=0, **geom), 1, n_runs
            )
        elif op == "ducc_syn_s2":
            alm = (rng.standard_normal((2, nalm)) + 1j * rng.standard_normal((2, nalm))).astype(
                np.complex128
            )
            alm[:, : lmax + 1].imag = 0.0
            first_s, times = _time_fn(
                lambda: ducc0.sht.synthesis(alm=alm, spin=2, **geom), 1, n_runs
            )
        elif op == "ducc_adj_s0":
            m = rng.standard_normal((1, npix)).astype(np.float64)
            first_s, times = _time_fn(
                lambda: ducc0.sht.adjoint_synthesis(map=m, spin=0, **geom), 1, n_runs
            )
        elif op == "ducc_adj_s2":
            m = rng.standard_normal((2, npix)).astype(np.float64)
            first_s, times = _time_fn(
                lambda: ducc0.sht.adjoint_synthesis(map=m, spin=2, **geom), 1, n_runs
            )
        else:
            raise ValueError(f"Unknown op: {op}")

        out["first_s"] = first_s
        out["mean_s"] = float(np.mean(times))
        out["min_s"] = float(np.min(times))
        out["std_s"] = float(np.std(times))
        out["times_s"] = times
        out["rss_before_mb"] = rss_before
        out["peak_rss_mb"] = _peak_rss_mb()
        return out

    if op.startswith("jax_"):
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        from narcissus.fields import sht

        sync = lambda x: x.block_until_ready()

        if op == "jax_alm2map_s0":
            alm_np = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(np.complex128)
            alm_np[: lmax + 1].imag = 0.0
            alm = jnp.asarray(alm_np)
            del alm_np
            fn = jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=0, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(alm), 1, n_runs, sync=sync)
        elif op == "jax_alm2map_s2":
            alm_np = (rng.standard_normal((2, nalm)) + 1j * rng.standard_normal((2, nalm))).astype(
                np.complex128
            )
            alm_np[:, : lmax + 1].imag = 0.0
            alm = jnp.asarray(alm_np)
            del alm_np
            fn = jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=2, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(alm), 1, n_runs, sync=sync)
        elif op == "jax_adj_s0":
            m_np = rng.standard_normal(npix).astype(np.float64)
            m = jnp.asarray(m_np)
            del m_np
            fn = jax.jit(lambda x: sht.adjoint_alm2map(x, lmax, spin=0, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(m), 1, n_runs, sync=sync)
        elif op == "jax_adj_s2":
            m_np = rng.standard_normal((2, npix)).astype(np.float64)
            m = jnp.asarray(m_np)
            del m_np
            fn = jax.jit(lambda x: sht.adjoint_alm2map(x, lmax, spin=2, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(m), 1, n_runs, sync=sync)
        elif op == "jax_map2alm_s0_unif3":
            m_np = rng.standard_normal(npix).astype(np.float64)
            m = jnp.asarray(m_np)
            del m_np
            fn = jax.jit(lambda x: sht.map2alm(x, lmax, spin=0, niter=3, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(m), 1, n_runs, sync=sync)
        elif op == "jax_map2alm_s2_unif3":
            m_np = rng.standard_normal((2, npix)).astype(np.float64)
            m = jnp.asarray(m_np)
            del m_np
            fn = jax.jit(lambda x: sht.map2alm(x, lmax, spin=2, niter=3, nthreads=nthreads))
            first_s, times = _time_fn(lambda: fn(m), 1, n_runs, sync=sync)
        else:
            raise ValueError(f"Unknown op: {op}")

        out["first_s"] = first_s
        out["mean_s"] = float(np.mean(times))
        out["min_s"] = float(np.min(times))
        out["std_s"] = float(np.std(times))
        out["times_s"] = times
        out["rss_before_mb"] = rss_before
        out["peak_rss_mb"] = _peak_rss_mb()
        return out

    raise ValueError(f"Unknown op: {op}")


def cmd_jaxbind_overhead(args: argparse.Namespace) -> dict:
    """Measure exact wall-time and memory/copy overhead of jaxbind around ducc0."""
    import ducc0
    import jax
    import jax.numpy as jnp
    from jaxbind import get_linear_call, load_kwargs
    from jaxbind.contrib.jaxducc0 import get_healpix_sht

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import sht

    nside = args.nside
    lmax = args.lmax
    nthreads = args.nthreads
    n_runs = args.nruns
    npix = 12 * nside * nside
    nalm = _nalm(lmax)
    n_real = 2 * nalm - lmax - 1

    rng = np.random.default_rng(7)
    hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    geom = dict(
        theta=hpx["theta"],
        phi0=hpx["phi0"],
        nphi=hpx["nphi"],
        ringstart=hpx["ringstart"],
        lmax=lmax,
        mmax=lmax,
        nthreads=nthreads,
    )

    # 1. Zero-copy pointer inspection through jaxbind FFI
    seen_ptrs = {}

    def _probe_syn(out, args_cb, kw_dump):
        (x,) = args_cb
        seen_ptrs["syn_in_ptr"] = int(x.__array_interface__["data"][0])
        seen_ptrs["syn_out_ptr"] = int(out[0].__array_interface__["data"][0])
        out[0][0, 0] = x[0, 0]

    def _probe_adj(out, args_cb, kw_dump):
        (x,) = args_cb
        seen_ptrs["adj_in_ptr"] = int(x.__array_interface__["data"][0])
        seen_ptrs["adj_out_ptr"] = int(out[0].__array_interface__["data"][0])
        out[0][0, 0] = x[0, 0]

    def _probe_abs(*a, **kw):
        return (((1, npix), np.dtype(np.float64)),)

    def _probe_abs_T(*a, **kw):
        return (((1, n_real), np.dtype(np.float64)),)

    probe = get_linear_call(_probe_syn, _probe_adj, _probe_abs, _probe_abs_T)
    r_test = jnp.ones((1, n_real), dtype=jnp.float64)
    (m_test,) = jax.jit(lambda x: probe(x))(r_test)
    m_test.block_until_ready()
    syn_in_same = int(np.asarray(r_test).__array_interface__["data"][0]) == seen_ptrs["syn_in_ptr"]
    syn_out_same = int(np.asarray(m_test).__array_interface__["data"][0]) == seen_ptrs["syn_out_ptr"]

    probe_T = jax.jit(
        lambda y: jax.linear_transpose(
            lambda x: probe(x)[0], jax.ShapeDtypeStruct((1, n_real), jnp.float64)
        )(y)[0]
    )
    r_out = probe_T(m_test)
    r_out.block_until_ready()
    adj_in_same = int(np.asarray(m_test).__array_interface__["data"][0]) == seen_ptrs["adj_in_ptr"]
    adj_out_same = int(np.asarray(r_out).__array_interface__["data"][0]) == seen_ptrs["adj_out_ptr"]
    del r_test, m_test, r_out
    gc.collect()

    # 2. Timed tiers for spin-0 synthesis:
    #    (a) direct ducc0 with preallocated map
    #    (b) jaxbind get_healpix_sht on realalm (includes _realalm2alm inside callback)
    #    (c) narcissus.fields.sht.alm2map on complex alm (includes complex_alm_to_real + jaxbind + _realalm2alm)
    alm_np = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(np.complex128)
    alm_np[:, : lmax + 1].imag = 0.0
    map_buf = np.empty((1, npix), dtype=np.float64)
    _, t_ducc_prealloc = _time_fn(
        lambda: ducc0.sht.synthesis(alm=alm_np, map=map_buf, spin=0, **geom), 1, n_runs
    )
    _, t_ducc_alloc = _time_fn(
        lambda: ducc0.sht.synthesis(alm=alm_np, spin=0, **geom), 1, n_runs
    )
    del map_buf
    gc.collect()

    alm_j = jnp.asarray(alm_np[0])
    realalm_j = sht.complex_alm_to_real(alm_j[None, :], lmax)
    realalm_j.block_until_ready()

    jb_syn = jax.jit(lambda r: get_healpix_sht(nside, lmax, lmax, spin=0, nthreads=nthreads)(r)[0])
    _, t_jaxbind_real = _time_fn(
        lambda: jb_syn(realalm_j), 1, n_runs, sync=lambda x: x.block_until_ready()
    )

    fwd_syn = jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=0, nthreads=nthreads))
    _, t_fwd_complex = _time_fn(
        lambda: fwd_syn(alm_j), 1, n_runs, sync=lambda x: x.block_until_ready()
    )

    # Also time just complex_alm_to_real + real_to_complex_alm packing alone
    pack_fn = jax.jit(lambda a: sht.complex_alm_to_real(a[None, :], lmax))
    _, t_pack = _time_fn(lambda: pack_fn(alm_j), 1, n_runs, sync=lambda x: x.block_until_ready())

    unpack_fn = jax.jit(lambda r: sht.real_to_complex_alm(r, lmax))
    _, t_unpack = _time_fn(
        lambda: unpack_fn(realalm_j), 1, n_runs, sync=lambda x: x.block_until_ready()
    )

    # 3. Timed tiers for spin-0 adjoint_synthesis
    m_np = rng.standard_normal((1, npix)).astype(np.float64)
    _, t_ducc_adj = _time_fn(
        lambda: ducc0.sht.adjoint_synthesis(map=m_np, spin=0, **geom), 1, n_runs
    )
    m_j = jnp.asarray(m_np[0])
    del m_np
    gc.collect()

    sht_op = get_healpix_sht(nside, lmax, lmax, spin=0, nthreads=nthreads)
    jb_adj = jax.jit(
        lambda y: jax.linear_transpose(
            lambda r: sht_op(r)[0], jax.ShapeDtypeStruct((1, n_real), jnp.float64)
        )(y[None, :])[0]
    )
    _, t_jaxbind_adj = _time_fn(lambda: jb_adj(m_j), 1, n_runs, sync=lambda x: x.block_until_ready())

    fwd_adj = jax.jit(lambda y: sht.adjoint_alm2map(y, lmax, spin=0, nthreads=nthreads))
    _, t_fwd_adj = _time_fn(lambda: fwd_adj(m_j), 1, n_runs, sync=lambda x: x.block_until_ready())

    return {
        "bench": "jaxbind_overhead",
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "map_gb": npix * 8 / 1e9,
        "alm_gb": nalm * 16 / 1e9,
        "zero_copy": {
            "syn_in_same_ptr": syn_in_same,
            "syn_out_same_ptr": syn_out_same,
            "adj_in_same_ptr": adj_in_same,
            "adj_out_same_ptr": adj_out_same,
        },
        "t_ducc_syn_prealloc_s": float(np.mean(t_ducc_prealloc)),
        "t_ducc_syn_alloc_s": float(np.mean(t_ducc_alloc)),
        "t_jaxbind_syn_real_s": float(np.mean(t_jaxbind_real)),
        "t_fwd_syn_complex_s": float(np.mean(t_fwd_complex)),
        "t_pack_complex_to_real_s": float(np.mean(t_pack)),
        "t_unpack_real_to_complex_s": float(np.mean(t_unpack)),
        "t_ducc_adj_s": float(np.mean(t_ducc_adj)),
        "t_jaxbind_adj_real_s": float(np.mean(t_jaxbind_adj)),
        "t_fwd_adj_complex_s": float(np.mean(t_fwd_adj)),
        "peak_rss_mb": _peak_rss_mb(),
    }


def cmd_stages(args: argparse.Namespace) -> dict:
    nside = args.nside
    lmax = args.lmax
    nthreads = args.nthreads
    n_shells = args.nshells
    ncorr = args.ncorr
    n_runs = args.nruns
    # For lmax > 2048, use smooth analytic positive-definite spectra so GLASS's solver converges cleanly
    base_npz = args.base_npz if lmax <= 2048 else None
    data = _make_shell_inputs(nside, lmax, n_shells, ncorr=ncorr, base_npz=base_npz)

    out = {
        "bench": "stages",
        "code": args.code,
        "nside": nside,
        "lmax": lmax,
        "nshells": n_shells,
        "ncorr": ncorr,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
    }

    if args.code == "glass":
        import camb
        import glass
        import glass.fields
        import glass.harmonics
        import healpy as hp
        from cosmology.compat.camb import Cosmology

        pars = camb.set_params(
            H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9
        )
        cosmo = Cosmology(camb.get_background(pars))
        zb = glass.distance_grid(cosmo, 0.0, 1.5, num=n_shells + 1)
        shells = glass.linear_windows(zb)
        fields = glass.lognormal_fields(shells)

        cls_mat = data["cls_mat"]
        cls_glass = [
            cls_mat[i, j].copy() if (i - j) <= ncorr else np.array([], dtype=np.float64)
            for i in range(n_shells)
            for j in range(i, -1, -1)
        ]

        # Stage 0: Gaussian spectrum solve (optional skip when already timed at another thread count)
        if args.skip_solve:
            gls = cls_glass
            t_solve = None
        else:
            t0 = time.perf_counter()
            gls = glass.solve_gaussian_spectra(fields, cls_glass)
            t_solve = time.perf_counter() - t0

        # Check if pixel weights exist for this nside
        use_pixw = nside <= 4096
        out["kappa_to_shear_weights"] = "pixel_weights" if use_pixw else "ring_weights_fallback"

        def run_one_staged(seed: int) -> dict:
            rng = np.random.default_rng(seed)
            t_alm = 0.0
            t_syn = 0.0
            t_ln = 0.0
            t_born = 0.0

            t_e2e_0 = time.perf_counter()
            mpc = glass.MultiPlaneConvergence(cosmo)

            # Mirror glass.fields._generate_grf + lognormal transform with per-stage timers
            nl = lmax + 1
            z_size = nl * (nl + 1) // 2
            cov = glass.fields.cls2cov(gls, nl, n_shells, ncorr)
            import collections

            y = collections.deque()
            for idx, (w, field, win) in enumerate(zip(glass.fields.iternorm(cov), fields, shells)):
                ta0 = time.perf_counter()
                z = rng.standard_normal((z_size, 2)) @ np.asarray([1.0, 1.0j])
                y.append(z)
                while len(y) > w.shape[-1]:
                    y.popleft()
                mis = w.shape[-1] - len(y)
                alm = sum(glass.harmonics.multalm(zi, w[..., k + mis]) for k, zi in enumerate(y))
                alm[:nl] = alm[:nl].real + alm[:nl].imag + 0j
                t_alm += time.perf_counter() - ta0

                ts0 = time.perf_counter()
                g_map = hp.alm2map(alm, nside, lmax=lmax, pol=False)
                t_syn += time.perf_counter() - ts0

                tl0 = time.perf_counter()
                # Lognormal transform (matching glass.fields.generate)
                gl_ii = gls[idx * (idx + 1) // 2]
                ell_ii = np.arange(gl_ii.shape[0], dtype=np.float64)
                var = float(np.sum(((2.0 * ell_ii + 1.0) / (4.0 * math.pi)) * gl_ii))
                delta_i = field(g_map, var)
                t_ln += time.perf_counter() - tl0

                tb0 = time.perf_counter()
                mpc.add_window(delta_i, win)
                t_born += time.perf_counter() - tb0

            tk0 = time.perf_counter()
            if use_pixw:
                (gamma,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
            else:
                # nside=8192 has no upstream healpy full_weights file; use ring weights (iter=3)
                kalm = hp.map2alm(mpc.kappa, lmax=lmax, pol=False, iter=3, use_weights=True)
                ell = np.arange(lmax + 1, dtype=np.float64)
                fl = np.where(
                    ell >= 2,
                    -np.sqrt((ell + 2) * (ell - 1) / np.maximum(ell * (ell + 1), 1.0)),
                    0.0,
                ) * data["pw_ratio"]
                e_alm = hp.almxfl(kalm, fl)
                g1, g2 = hp.alm2map_spin([e_alm, np.zeros_like(e_alm)], nside, 2, lmax)
                gamma = g1 + 1j * g2
            _ = float(gamma.real[0])
            t_k2s = time.perf_counter() - tk0
            t_total = time.perf_counter() - t_e2e_0
            return {
                "alm_gen_corr_s": t_alm,
                "synthesis_s": t_syn,
                "lognormal_s": t_ln,
                "born_s": t_born,
                "kappa_to_shear_s": t_k2s,
                "e2e_s": t_total,
            }

        # Warmup + timed runs
        _ = run_one_staged(999)
        runs = [run_one_staged(1000 + r) for r in range(n_runs)]

        out["t_solve_s"] = t_solve
        out["t_compile_s"] = 0.0
        for k in runs[0]:
            out[k] = float(np.mean([r[k] for r in runs]))
            out[k + "_std"] = float(np.std([r[k] for r in runs]))
        out["peak_rss_mb"] = _peak_rss_mb()
        return out

    if args.code == "narcissus":
        import ducc0
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        from narcissus.fields import lensing, lognormal, sht

        out["ducc0_version"] = ducc0.__version__
        cls_mat = jnp.asarray(data["cls_mat"])
        z_eff = jnp.asarray(data["z_eff"])
        w_lens = jnp.asarray(data["w_lens"])
        chi = jnp.asarray(data["chi"])
        h_over_h0 = jnp.asarray(data["h_over_h0"])
        omega_m0 = float(data["omega_m0"])
        pw_ratio = jnp.asarray(data["pw_ratio"])

        # Match lensing.kappa_to_shear default: pixel weights with niter=1 when available,
        # uniform weights with niter=3 at nside=8192 where no pixel-weight file exists.
        if sht.has_pixel_weights(nside):
            w_pix = jnp.asarray(sht.load_pixel_weights(nside), dtype=jnp.float64)
            eff_niter = 1
            out["kappa_to_shear_weights"] = "pixel_niter1"
        else:
            w_pix = "uniform"
            eff_niter = 3
            out["kappa_to_shear_weights"] = "uniform_niter3"

        # Stage 0: solve
        if args.skip_solve:
            gls = cls_mat
            t_solve = None
        else:
            t0 = time.perf_counter()
            gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
            gls.block_until_ready()
            t_solve = time.perf_counter() - t0

        diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
        variances = lognormal.cl2var(diag_gls)
        n_real = 2 * sht.nalm(lmax) - lmax - 1

        # Separate JIT-compiled stage functions for exact stage attribution
        fn_corr = jax.jit(lambda z: lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr))
        fn_syn = jax.jit(
            lambda alms: jnp.stack(
                [sht.alm2map(alms[i], nside, lmax=lmax, spin=0, nthreads=nthreads) for i in range(n_shells)],
                axis=0,
            )
        )
        fn_ln = jax.jit(lambda g_maps: jnp.expm1(g_maps - 0.5 * variances[:, None]))
        fn_born = jax.jit(
            lambda deltas: lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
        )
        fn_k2s = jax.jit(
            lambda k: lensing.kappa_to_shear(
                k, lmax=lmax, niter=eff_niter, weights=w_pix, pixwin_ratio=pw_ratio, nthreads=nthreads
            )
        )

        @jax.jit
        def fn_e2e(latents):
            alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, nside, lmax=lmax, nthreads=nthreads
            )
            kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
            gamma = lensing.kappa_to_shear(
                kappas[-1], lmax=lmax, niter=eff_niter, weights=w_pix, pixwin_ratio=pw_ratio, nthreads=nthreads
            )
            return gamma

        rng = np.random.default_rng(999)
        z_warm = jnp.asarray(rng.standard_normal((n_shells, n_real)))
        z_warm.block_until_ready()

        # Time E2E compile + steady state first (clean memory)
        tc0 = time.perf_counter()
        g_warm = fn_e2e(z_warm)
        g_warm.block_until_ready()
        t_compile = time.perf_counter() - tc0
        del g_warm

        e2e_times = []
        rng_times = []
        for r in range(n_runs):
            tr0 = time.perf_counter()
            z_r = jnp.asarray(np.random.default_rng(1000 + r).standard_normal((n_shells, n_real)))
            z_r.block_until_ready()
            rng_times.append(time.perf_counter() - tr0)
            te0 = time.perf_counter()
            g_r = fn_e2e(z_r)
            g_r.block_until_ready()
            e2e_times.append(time.perf_counter() - te0)
            del g_r, z_r
        gc.collect()

        # Now time individual stages (warmup + n_runs)
        alms_w = fn_corr(z_warm); alms_w.block_until_ready()
        gmaps_w = fn_syn(alms_w); gmaps_w.block_until_ready()
        deltas_w = fn_ln(gmaps_w); deltas_w.block_until_ready()
        kappas_w = fn_born(deltas_w); kappas_w.block_until_ready()
        gam_w = fn_k2s(kappas_w[-1]); gam_w.block_until_ready()
        del alms_w, gmaps_w, deltas_w, kappas_w, gam_w
        gc.collect()

        t_corr_l, t_syn_l, t_ln_l, t_born_l, t_k2s_l = [], [], [], [], []
        for r in range(n_runs):
            t0 = time.perf_counter()
            alms = fn_corr(z_warm); alms.block_until_ready()
            t_corr_l.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            gmaps = fn_syn(alms); gmaps.block_until_ready()
            t_syn_l.append(time.perf_counter() - t0)
            del alms

            t0 = time.perf_counter()
            deltas = fn_ln(gmaps); deltas.block_until_ready()
            t_ln_l.append(time.perf_counter() - t0)
            del gmaps

            t0 = time.perf_counter()
            kappas = fn_born(deltas); kappas.block_until_ready()
            t_born_l.append(time.perf_counter() - t0)
            del deltas

            t0 = time.perf_counter()
            gam = fn_k2s(kappas[-1]); gam.block_until_ready()
            t_k2s_l.append(time.perf_counter() - t0)
            del kappas, gam
            gc.collect()

        out["t_solve_s"] = t_solve
        out["t_compile_s"] = t_compile
        out["rng_host_s"] = float(np.mean(rng_times))
        out["alm_gen_corr_s"] = float(np.mean(t_corr_l))
        out["synthesis_s"] = float(np.mean(t_syn_l))
        out["lognormal_s"] = float(np.mean(t_ln_l))
        out["born_s"] = float(np.mean(t_born_l))
        out["kappa_to_shear_s"] = float(np.mean(t_k2s_l))
        out["e2e_s"] = float(np.mean(e2e_times))
        out["e2e_s_std"] = float(np.std(e2e_times))
        out["e2e_with_rng_s"] = float(np.mean(e2e_times) + np.mean(rng_times))
        out["peak_rss_mb"] = _peak_rss_mb()
        return out

    raise ValueError(f"Unknown code: {args.code}")


def cmd_grad(args: argparse.Namespace) -> dict:
    """Measure forward and value_and_grad time and peak RSS for scalar loss on final shear map."""
    import ducc0
    import jax
    import jax.numpy as jnp

    use_f32 = args.mode.endswith("_f32")
    use_ckpt = args.mode.startswith("ckpt_stream")
    # Keep jax_enable_x64=True even in float32 mode so jaxbind's HEALPix geometry arrays
    # (theta/phi0 float64, nphi/ringstart uint64) are not downcast to float32/uint32.
    jax.config.update("jax_enable_x64", True)
    rdtype = jnp.float32 if use_f32 else jnp.float64

    from narcissus.fields import lensing, lognormal, sht

    nside = args.nside
    lmax = args.lmax
    n_shells = args.nshells
    ncorr = args.ncorr
    nthreads = args.nthreads
    n_runs = args.nruns

    # For lmax > 2048, use smooth analytic positive-definite spectra so GLASS's solver converges cleanly
    base_npz = args.base_npz if lmax <= 2048 else None
    data = _make_shell_inputs(nside, lmax, n_shells, ncorr=ncorr, base_npz=base_npz)
    # Build gls directly (use cls_mat as gls for grad memory/timing benchmark so we don't spend
    # minutes solving 200 spectra at lmax=16384 just to benchmark reverse-mode memory)
    gls = jnp.asarray(data["cls_mat"], dtype=jnp.float64)
    diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
    variances = lognormal.cl2var(diag_gls).astype(rdtype)
    z_eff = jnp.asarray(data["z_eff"], dtype=jnp.float64)
    w_lens = jnp.asarray(data["w_lens"], dtype=jnp.float64)
    chi = jnp.asarray(data["chi"], dtype=jnp.float64)
    h_over_h0 = jnp.asarray(data["h_over_h0"], dtype=jnp.float64)
    omega_m0 = float(data["omega_m0"])
    pw_ratio = jnp.asarray(data["pw_ratio"], dtype=rdtype)

    if sht.has_pixel_weights(nside):
        w_pix = jnp.asarray(sht.load_pixel_weights(nside), dtype=rdtype)
        eff_niter = 1
    else:
        w_pix = "uniform"
        eff_niter = 3

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(123)
    latents = jnp.asarray(rng.standard_normal((n_shells, n_real)).astype(np.float32 if use_f32 else np.float64))
    latents.block_until_ready()

    if not use_ckpt:
        def forward_gamma(z):
            alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
            deltas = lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, nside, lmax=lmax, nthreads=nthreads
            )
            kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
            gamma = lensing.kappa_to_shear(
                kappas[-1], lmax=lmax, niter=eff_niter, weights=w_pix, pixwin_ratio=pw_ratio, nthreads=nthreads
            )
            return gamma
    else:
        def forward_gamma(z):
            alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr)
            res = lensing.stream_born_lensing(
                alms,
                variances,
                z_eff,
                w_lens,
                chi,
                h_over_h0,
                omega_m0,
                nside=nside,
                lmax=lmax,
                grid="healpix",
                checkpoint=True,
                nthreads=nthreads,
            )
            return lensing.kappa_to_shear(
                res.kappa_sources,
                lmax=lmax,
                nside=nside,
                niter=eff_niter,
                weights=w_pix,
                pixwin_ratio=pw_ratio,
                nthreads=nthreads,
            )

    def loss_fn(z):
        gamma = forward_gamma(z)
        return 0.5 * jnp.mean(gamma * gamma)

    fwd_jit = jax.jit(forward_gamma)
    vg_jit = jax.jit(jax.value_and_grad(loss_fn))

    # Forward timing & peak RSS
    tf_c, tf_times = _time_fn(lambda: fwd_jit(latents), 1, n_runs, sync=lambda x: x.block_until_ready())
    rss_fwd = _peak_rss_mb()

    # value_and_grad timing & peak RSS
    tvg_c, tvg_times = _time_fn(
        lambda: vg_jit(latents), 1, n_runs, sync=lambda x: x[1].block_until_ready()
    )
    rss_vg = _peak_rss_mb()

    return {
        "bench": "grad",
        "ducc0_version": ducc0.__version__,
        "mode": args.mode,
        "nside": nside,
        "lmax": lmax,
        "nshells": n_shells,
        "ncorr": ncorr,
        "nthreads": nthreads,
        "dtype": "float32" if use_f32 else "float64",
        "checkpointed": use_ckpt,
        "hostname": platform.node(),
        "t_fwd_compile_s": tf_c,
        "t_fwd_s": float(np.mean(tf_times)),
        "t_vg_compile_s": tvg_c,
        "t_vg_s": float(np.mean(tvg_times)),
        "vg_over_fwd": float(np.mean(tvg_times) / np.mean(tf_times)),
        "rss_fwd_mb": rss_fwd,
        "rss_vg_mb": rss_vg,
    }


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_raw = sub.add_parser("raw")
    p_raw.add_argument("--op", required=True)
    p_raw.add_argument("--nside", type=int, required=True)
    p_raw.add_argument("--lmax", type=int, required=True)
    p_raw.add_argument("--nthreads", type=int, required=True)
    p_raw.add_argument("--nruns", type=int, default=3)

    p_ov = sub.add_parser("jaxbind_overhead")
    p_ov.add_argument("--nside", type=int, required=True)
    p_ov.add_argument("--lmax", type=int, required=True)
    p_ov.add_argument("--nthreads", type=int, required=True)
    p_ov.add_argument("--nruns", type=int, default=3)

    p_st = sub.add_parser("stages")
    p_st.add_argument("--code", choices=["glass", "narcissus"], required=True)
    p_st.add_argument("--nside", type=int, required=True)
    p_st.add_argument("--lmax", type=int, required=True)
    p_st.add_argument("--nthreads", type=int, required=True)
    p_st.add_argument("--nshells", type=int, default=5)
    p_st.add_argument("--ncorr", type=int, default=3)
    p_st.add_argument("--nruns", type=int, default=3)
    p_st.add_argument("--skip-solve", action="store_true")
    p_st.add_argument("--base-npz", default=str(Path(__file__).resolve().parent.parent / "validation" / "results" / "bench_inputs_nside1024.npz"))

    p_gr = sub.add_parser("grad")
    p_gr.add_argument("--mode", choices=["standard_f64", "ckpt_stream_f64", "standard_f32", "ckpt_stream_f32"], required=True)
    p_gr.add_argument("--nside", type=int, required=True)
    p_gr.add_argument("--lmax", type=int, required=True)
    p_gr.add_argument("--nshells", type=int, required=True)
    p_gr.add_argument("--ncorr", type=int, default=3)
    p_gr.add_argument("--nthreads", type=int, required=True)
    p_gr.add_argument("--nruns", type=int, default=2)
    p_gr.add_argument("--base-npz", default=str(Path(__file__).resolve().parent.parent / "validation" / "results" / "bench_inputs_nside1024.npz"))

    args = p.parse_args()
    if args.cmd == "raw":
        res = cmd_raw(args)
    elif args.cmd == "jaxbind_overhead":
        res = cmd_jaxbind_overhead(args)
    elif args.cmd == "stages":
        res = cmd_stages(args)
    elif args.cmd == "grad":
        res = cmd_grad(args)
    else:
        raise ValueError(args.cmd)

    print("JSON_RESULT:" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
