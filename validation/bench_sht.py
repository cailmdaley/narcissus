"""Head-to-head spherical harmonic transform benchmark: one backend, one configuration per process.

Times steady-state synthesis (alm -> map) and single-pass analysis (map -> alm) for one
backend on one grid, then checks both against `ducc0` in `float64` on the identical grid.
Each call runs in a fresh process so the peak resident memory (`VmHWM`) belongs to that
backend alone; the reference transforms run after the memory reading.

Backends and the grids they support:

- `ducc0`: `ducc0.sht` called directly from NumPy (HEALPix, Gauss-Legendre).
- `narcissus`: `narcissus.fields.sht`, the JAX wrapper around `ducc0` (HEALPix, Gauss-Legendre).
- `healpy`: `healpy.alm2map` / `map2alm` (libsharp; HEALPix only).
- `jax_healpy`: `jax_healpy` (`ducc0` on CPU; HEALPix only).
- `s2fft`: `s2fft.inverse` / `forward` with `method="jax"` (CPU or GPU) or `"jax_cuda"` (GPU).
- `shtns`: SHTns on its Gauss grid (CPU, or GPU when built with CUDA).
- `torch_harmonics`: `RealSHT` / `InverseRealSHT` on the Legendre-Gauss grid (spin 0 only).

On the HEALPix grid "analysis" is one pass of quadrature with uniform weights (`niter = 0`),
compared against the same operator in `ducc0`; on the Gauss-Legendre grid it is the exact
transform, compared against the input coefficients.

Usage, from the repository root inside `validation/slurm/run.sh`:

    python validation/bench_sht.py --backend ducc0 --grid healpix --lmax 4096 --spin 2 --nthreads 32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import numpy as np


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _cpu_model() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _nalm(lmax: int) -> int:
    return (lmax + 1) * (lmax + 2) // 2


def _random_alm(lmax: int, ncomp: int, rng: np.random.Generator) -> np.ndarray:
    """White coefficients in healpy m-major order, real at m = 0, shape `(ncomp, nalm)`."""
    n = _nalm(lmax)
    alm = (rng.standard_normal((ncomp, n)) + 1j * rng.standard_normal((ncomp, n))) / math.sqrt(2.0)
    alm[:, : lmax + 1] = alm[:, : lmax + 1].real * math.sqrt(2.0)
    alm[:, :2] = 0.0
    alm[:, lmax + 1] = 0.0  # (l, m) = (1, 1)
    return alm


def _grid_shape(grid: str, lmax: int, nside: int | None, backend: str = "ducc0") -> tuple:
    """Map shape: HEALPix pixels, or `(ntheta, nphi)` Gauss-Legendre rings.

    s2fft fixes `(lmax + 1, 2 lmax + 1)`. The others use `narcissus.fields.sht.gl_shape`'s grid:
    a multiple of four rings and an even FFT-friendly `nphi`. SHTns needs both: an odd ring
    count sends it down a slow single-threaded path (0.62 s against 0.035 s at `lmax = 2048`,
    32 threads), and its GPU transforms are wrong unless the count is a multiple of four or
    fall back to the CPU for some odd `nphi` (16875 at `lmax = 8192`).
    """
    if grid == "healpix":
        return (12 * nside * nside,)
    if backend.startswith("s2fft"):
        return (lmax + 1, 2 * lmax + 1)
    import ducc0

    ntheta = -(-(lmax + 1) // 4) * 4
    nphi = int(ducc0.fft.good_size(2 * lmax + 1, True))
    while nphi % 2:
        nphi = int(ducc0.fft.good_size(nphi + 1, True))
    return (ntheta, nphi)


def _ducc0_reference(alm: np.ndarray, grid: str, lmax: int, nside: int | None, spin: int, nthreads: int, backend: str):
    """`float64` synthesis of `alm` and one-pass analysis of that map, from `ducc0`."""
    import ducc0

    if grid == "healpix":
        base = ducc0.healpix.Healpix_Base(nside, "RING")
        geom = base.sht_info()
        m = ducc0.sht.synthesis(alm=alm, lmax=lmax, spin=spin, nthreads=nthreads, **geom)
        a = ducc0.sht.adjoint_synthesis(map=m, lmax=lmax, spin=spin, nthreads=nthreads, **geom)
        a *= 4.0 * math.pi / m.shape[-1]
        return m, a
    ntheta, nphi = _grid_shape(grid, lmax, nside, backend)
    m = ducc0.sht.synthesis_2d(alm=alm, lmax=lmax, spin=spin, geometry="GL", ntheta=ntheta, nphi=nphi, nthreads=nthreads)
    return m, alm


class _Backend:
    """A synthesis/analysis pair on one grid, with conversions to the common layout."""

    device = "cpu"

    def to_input(self, alm):  # common (ncomp, nalm) complex128 -> backend layout
        return alm

    def from_map(self, m):  # backend map -> (ncomp, *grid) float64
        return np.asarray(m)

    def from_alm(self, a):  # backend alm -> (ncomp, nalm) complex128
        return np.asarray(a)

    def map_input(self, m):  # common map -> backend map layout
        return m

    def block(self, x):
        return x


class Ducc0(_Backend):
    def __init__(self, grid, lmax, nside, spin, dtype, nthreads):
        import ducc0

        self.grid, self.lmax, self.spin, self.nthreads = grid, lmax, spin, nthreads
        self.cdtype = np.complex64 if dtype == "float32" else np.complex128
        self.rdtype = np.float32 if dtype == "float32" else np.float64
        if grid == "healpix":
            self.geom = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
            self.w = 4.0 * math.pi / (12 * nside * nside)
        else:
            self.shape = _grid_shape(grid, lmax, nside)
            self.wgl = ducc0.sht.get_gridweights("GL", self.shape[0]).astype(self.rdtype)[:, None] * (
                2.0 * math.pi / self.shape[1]
            )
        self.sht = ducc0.sht

    def to_input(self, alm):
        return alm.astype(self.cdtype)

    def map_input(self, m):
        return m.astype(self.rdtype)

    def synth(self, alm):
        if self.grid == "healpix":
            return self.sht.synthesis(alm=alm, lmax=self.lmax, spin=self.spin, nthreads=self.nthreads, **self.geom)
        return self.sht.synthesis_2d(
            alm=alm, lmax=self.lmax, spin=self.spin, geometry="GL",
            ntheta=self.shape[0], nphi=self.shape[1], nthreads=self.nthreads,
        )

    def analysis(self, m):
        if self.grid == "healpix":
            a = self.sht.adjoint_synthesis(map=m, lmax=self.lmax, spin=self.spin, nthreads=self.nthreads, **self.geom)
            a *= self.w
            return a
        return self.sht.analysis_2d(map=m, lmax=self.lmax, spin=self.spin, geometry="GL", nthreads=self.nthreads)


class Narcissus(_Backend):
    def __init__(self, grid, lmax, nside, spin, dtype, nthreads):
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        from narcissus.fields import sht

        self.jnp = jnp
        self.cdtype = jnp.complex64 if dtype == "float32" else jnp.complex128
        self.rdtype = jnp.float32 if dtype == "float32" else jnp.float64
        self.spin = spin
        if grid == "healpix":
            w = 4.0 * math.pi / (12 * nside * nside)
            self._synth = jax.jit(lambda a: sht.alm2map(a, nside, lmax, spin=spin, nthreads=nthreads))
            self._ana = jax.jit(lambda m: sht.adjoint_alm2map(m, lmax, spin=spin, nthreads=nthreads) * w)
        else:
            nt, nph = _grid_shape(grid, lmax, nside)
            self._synth = jax.jit(lambda a: sht.alm2map_gl(a, lmax, spin=spin, ntheta=nt, nphi=nph, nthreads=nthreads))
            self._ana = jax.jit(lambda m: sht.map2alm_gl(m, lmax, spin=spin, nthreads=nthreads))

    def to_input(self, alm):
        a = self.jnp.asarray(alm, dtype=self.cdtype)
        return a[0] if self.spin == 0 else a

    def map_input(self, m):
        return self.jnp.asarray(m[0] if self.spin == 0 else m, dtype=self.rdtype)

    def from_map(self, m):
        m = np.asarray(m)
        return m[None] if self.spin == 0 else m

    def from_alm(self, a):
        a = np.asarray(a)
        return a[None] if self.spin == 0 else a

    def block(self, x):
        return x.block_until_ready()

    def synth(self, alm):
        return self._synth(alm)

    def analysis(self, m):
        return self._ana(m)


class Healpy(_Backend):
    def __init__(self, grid, lmax, nside, spin, dtype, nthreads):
        import healpy as hp

        if grid != "healpix":
            raise ValueError("healpy transforms only HEALPix grids")
        self.hp, self.nside, self.lmax, self.spin = hp, nside, lmax, spin
        self.cdtype = np.complex64 if dtype == "float32" else np.complex128
        self.rdtype = np.float32 if dtype == "float32" else np.float64

    def to_input(self, alm):
        return alm.astype(self.cdtype)

    def map_input(self, m):
        return m.astype(self.rdtype)

    def synth(self, alm):
        if self.spin == 0:
            return self.hp.alm2map(alm[0], self.nside, lmax=self.lmax, pixwin=False)
        return np.asarray(self.hp.alm2map_spin(list(alm), self.nside, self.spin, self.lmax))

    def analysis(self, m):
        if self.spin == 0:
            return self.hp.map2alm(m[0], lmax=self.lmax, iter=0)
        return np.asarray(self.hp.map2alm_spin(list(m), self.spin, lmax=self.lmax))

    def from_map(self, m):
        m = np.asarray(m)
        return m[None] if m.ndim == 1 else m

    def from_alm(self, a):
        a = np.asarray(a)
        return a[None] if a.ndim == 1 else a


class JaxHealpy(_Backend):
    def __init__(self, grid, lmax, nside, spin, dtype, nthreads):
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import jax_healpy as jhp

        if grid != "healpix":
            raise ValueError("jax_healpy transforms only HEALPix grids")
        self.jnp, self.spin = jnp, spin
        self.cdtype = jnp.complex64 if dtype == "float32" else jnp.complex128
        self.rdtype = jnp.float32 if dtype == "float32" else jnp.float64
        if spin == 0:
            self._synth = jax.jit(lambda a: jhp.alm2map(a, nside, lmax=lmax, pol=False, healpy_ordering=True))
            self._ana = jax.jit(lambda m: jhp.map2alm(m, lmax=lmax, iter=0, pol=False, healpy_ordering=True))
        else:
            self._synth = jax.jit(lambda a: jnp.stack(jhp.alm2map_spin((a[0], a[1]), nside, spin, lmax=lmax, healpy_ordering=True)))
            self._ana = jax.jit(lambda m: jnp.stack(jhp.map2alm_spin((m[0], m[1]), spin, lmax=lmax, iter=0, healpy_ordering=True)))

    def to_input(self, alm):
        a = self.jnp.asarray(alm, dtype=self.cdtype)
        return a[0] if self.spin == 0 else a

    def map_input(self, m):
        return self.jnp.asarray(m[0] if self.spin == 0 else m, dtype=self.rdtype)

    def from_map(self, m):
        m = np.asarray(m)
        return m[None] if self.spin == 0 else m

    def from_alm(self, a):
        a = np.asarray(a)
        return a[None] if self.spin == 0 else a

    def block(self, x):
        return x.block_until_ready()

    def synth(self, alm):
        return self._synth(alm)

    def analysis(self, m):
        return self._ana(m)


class S2fft(_Backend):
    """s2fft on its `healpix` or `gl` sampling; spin 2 as one complex field `_2a_lm = -(E + iB)`."""

    def __init__(self, grid, lmax, nside, spin, dtype, nthreads, method="jax"):
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import s2fft
        from s2fft.sampling import s2_samples

        self.jnp, self.s2, self.spin, self.lmax, self.grid = jnp, s2_samples, spin, lmax, grid
        self.device = jax.devices()[0].platform
        self.cdtype = jnp.complex64 if dtype == "float32" else jnp.complex128
        self.rdtype = jnp.float32 if dtype == "float32" else jnp.float64
        L = lmax + 1
        self.L = L
        sampling = "healpix" if grid == "healpix" else "gl"
        reality = spin == 0
        kw = dict(L=L, spin=spin, nside=nside if grid == "healpix" else None, sampling=sampling,
                  method=method, reality=reality)
        self._synth = jax.jit(lambda f: s2fft.inverse(f, **kw))
        if grid == "healpix":
            self._ana = jax.jit(lambda m: s2fft.forward(m, iter=0, **kw))
        else:
            self._ana = jax.jit(lambda m: s2fft.forward(m, **kw))

    def to_input(self, alm):
        if self.spin == 0:
            f = self.s2.flm_hp_to_2d(alm[0], self.L)
        else:
            e, b = alm
            plus = self.s2.flm_hp_to_2d(-(e + 1j * b), self.L)   # m >= 0 entries of _2a_lm
            minus = self.s2.flm_hp_to_2d(-(e - 1j * b), self.L)  # m >= 0 entries of _-2a_lm
            # m < 0: _2a_{l,-m} = (-1)^m conj(_-2a_{l,m}); flm_hp_to_2d filled them from `plus`.
            L = self.L
            m = np.arange(L)
            f = plus.copy()
            f[:, L - 1 - m] = ((-1.0) ** m)[None, :] * np.conj(minus[:, L - 1 + m])
        return self.jnp.asarray(f, dtype=self.cdtype)

    def from_map(self, m):
        m = np.asarray(m)
        if self.spin == 0:
            return m.real[None]
        return np.stack([m.real, m.imag])

    def map_input(self, m):
        if self.spin == 0:
            return self.jnp.asarray(m[0], dtype=self.rdtype)
        return self.jnp.asarray(m[0] + 1j * m[1], dtype=self.cdtype)

    def from_alm(self, f):
        f = np.asarray(f)
        if self.spin == 0:
            return self.s2.flm_2d_to_hp(f, self.L)[None]
        L = self.L
        plus = self.s2.flm_2d_to_hp(f, L)  # _2a_lm at m >= 0
        m = np.arange(L)
        g = f.copy()
        g[:, L - 1 + m] = ((-1.0) ** m)[None, :] * np.conj(f[:, L - 1 - m])
        minus = self.s2.flm_2d_to_hp(g, L)  # _-2a_lm at m >= 0
        e = -(plus + minus) / 2.0
        b = -(plus - minus) / 2.0j
        return np.stack([e, b])

    def block(self, x):
        return x.block_until_ready()

    def synth(self, f):
        return self._synth(f)

    def analysis(self, m):
        return self._ana(m)


class Shtns(_Backend):
    """SHTns on its Gauss grid: spin 0, or spin 1 as spheroidal/toroidal vectors (it has no spin 2).

    For spin 1 the spheroidal and toroidal coefficients are `S = E / sqrt(l (l + 1))` and
    `T = -B / sqrt(l (l + 1))`, and `(v_theta, v_phi)` equal the `ducc0` spin-1 `(Q, U)`.
    """

    def __init__(self, grid, lmax, nside, spin, dtype, nthreads, gpu=False):
        import shtns

        if grid != "gl" or spin == 2:
            raise ValueError("SHTns: Gauss grid, spin 0 or 1")
        self.spin, self.lmax = spin, lmax
        self.nt, self.nph = _grid_shape(grid, lmax, nside, "shtns")
        self.sh = shtns.sht(lmax, lmax, 1, shtns.sht_orthonormal, nthreads)
        flags = shtns.sht_gauss | shtns.SHT_PHI_CONTIGUOUS
        if gpu:
            flags |= shtns.SHT_ALLOW_GPU
            self.device = "gpu"
        self.sh.set_grid(self.nt, self.nph, flags=flags, polar_opt=0)
        ell = self.sh.l.astype(np.float64)
        self.norm = np.where(ell > 0, 1.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0)

    def to_input(self, alm):
        if self.spin == 0:
            return (np.ascontiguousarray(alm[0]),)
        return (np.ascontiguousarray(alm[0] * self.norm), np.ascontiguousarray(-alm[1] * self.norm))

    def map_input(self, m):
        return tuple(np.ascontiguousarray(x, dtype=np.float64) for x in m)

    def synth(self, a):
        return self.sh.synth(*a)

    def analysis(self, m):
        return self.sh.analys(*m)

    def from_map(self, m):
        return np.asarray(m)[None] if self.spin == 0 else np.stack(m)

    def from_alm(self, a):
        if self.spin == 0:
            return np.asarray(a)[None]
        s, t = a
        inv = np.where(self.norm > 0, 1.0 / np.where(self.norm > 0, self.norm, 1.0), 0.0)
        return np.stack([s * inv, -t * inv])


class TorchHarmonics(_Backend):
    """torch-harmonics `RealSHT`/`InverseRealSHT` on the Legendre-Gauss grid (orthonormal, Condon-Shortley)."""

    def __init__(self, grid, lmax, nside, spin, dtype, nthreads, gpu=False):
        import torch
        import torch_harmonics as th

        if grid != "gl" or spin != 0:
            raise ValueError("torch-harmonics: Legendre-Gauss grid, spin 0 only")
        torch.set_num_threads(nthreads)
        self.torch = torch
        self.dev = torch.device("cuda" if gpu else "cpu")
        self.device = "gpu" if gpu else "cpu"
        self.tdtype = torch.float32 if dtype == "float32" else torch.float64
        self.lmax = lmax
        self.nt, self.nph = _grid_shape(grid, lmax, nside)
        kw = dict(lmax=lmax + 1, mmax=lmax + 1, grid="legendre-gauss", norm="ortho")
        self.inv = th.InverseRealSHT(self.nt, self.nph, **kw).to(self.dev, dtype=self.tdtype)
        self.fwd = th.RealSHT(self.nt, self.nph, **kw).to(self.dev, dtype=self.tdtype)
        ell = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
        mm = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
        self.idx = (ell, mm)

    def to_input(self, alm):
        c = np.zeros((self.lmax + 1, self.lmax + 1), dtype=np.complex128)
        c[self.idx] = alm[0]
        ctype = self.torch.complex64 if self.tdtype == self.torch.float32 else self.torch.complex128
        return self.torch.as_tensor(c, dtype=ctype, device=self.dev)

    def map_input(self, m):
        return self.torch.as_tensor(m[0], dtype=self.tdtype, device=self.dev)

    def from_map(self, m):
        return m.cpu().numpy()[None]

    def from_alm(self, c):
        return c.cpu().numpy()[self.idx][None]

    def block(self, x):
        if self.device == "gpu":
            self.torch.cuda.synchronize()
        return x

    def synth(self, c):
        with self.torch.no_grad():
            return self.inv(c)

    def analysis(self, m):
        with self.torch.no_grad():
            return self.fwd(m)


def _gpu_peak_gib(backend) -> float | None:
    if backend.device != "gpu":
        return None
    if isinstance(backend, TorchHarmonics):
        return backend.torch.cuda.max_memory_allocated() / 1024.0**3
    try:
        import jax

        stats = jax.devices()[0].memory_stats()
        return stats.get("peak_bytes_in_use", float("nan")) / 1024.0**3
    except Exception:  # noqa: BLE001 - memory stats are backend-specific
        return None


def _time(fn, x, block, nruns):
    t0 = time.perf_counter()
    y = block(fn(x))
    t_first = time.perf_counter() - t0
    ts = []
    for _ in range(nruns):
        t0 = time.perf_counter()
        y = block(fn(x))
        ts.append(time.perf_counter() - t0)
    return y, t_first, ts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True,
                   choices=["ducc0", "narcissus", "healpy", "jax_healpy", "s2fft", "s2fft_cuda", "shtns", "torch_harmonics"])
    p.add_argument("--grid", choices=["healpix", "gl"], default="healpix")
    p.add_argument("--lmax", type=int, required=True)
    p.add_argument("--nside", type=int, default=None)
    p.add_argument("--spin", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--nruns", type=int, default=5)
    args = p.parse_args()
    nside = args.nside if args.nside is not None else args.lmax // 2

    classes = {"ducc0": Ducc0, "narcissus": Narcissus, "healpy": Healpy, "jax_healpy": JaxHealpy,
               "s2fft": S2fft, "shtns": Shtns, "torch_harmonics": TorchHarmonics}
    ctor_args = (args.grid, args.lmax, nside, args.spin, args.dtype, args.nthreads)
    if args.backend == "s2fft_cuda":
        be = S2fft(*ctor_args, method="jax_cuda")
    elif args.backend in ("shtns", "torch_harmonics"):
        be = classes[args.backend](*ctor_args, gpu=args.gpu)
    else:
        be = classes[args.backend](*ctor_args)

    rng = np.random.default_rng(1234)
    ncomp = 1 if args.spin == 0 else 2
    alm = _random_alm(args.lmax, ncomp, rng)
    alm_in = be.to_input(alm)

    m_out, t_syn_first, t_syn = _time(be.synth, alm_in, be.block, args.nruns)
    m_common = be.from_map(m_out)
    del m_out
    m_in = be.map_input(m_common)
    a_out, t_ana_first, t_ana = _time(be.analysis, m_in, be.block, args.nruns)
    a_common = be.from_alm(a_out)
    del a_out, m_in
    rss = _peak_rss_gib()
    gpu_peak = _gpu_peak_gib(be)

    m_ref, a_ref = _ducc0_reference(alm, args.grid, args.lmax, nside, args.spin, max(args.nthreads, 1), args.backend)
    m_common = m_common.reshape(m_ref.shape)
    err_syn = float(np.sqrt(np.mean((m_common - m_ref) ** 2) / np.mean(m_ref**2)))
    # Analysis is checked on the map the reference produced, so errors do not compound.
    a2 = be.from_alm(be.block(be.analysis(be.map_input(m_ref)))).reshape(a_ref.shape)
    err_ana = float(np.sqrt(np.mean(np.abs(a2 - a_ref) ** 2) / np.mean(np.abs(a_ref) ** 2)))

    row = {
        "backend": args.backend,
        "device": be.device,
        "grid": args.grid,
        "lmax": args.lmax,
        "nside": nside if args.grid == "healpix" else None,
        "spin": args.spin,
        "map_shape": list(m_ref.shape[1:]),
        "dtype": args.dtype,
        "nthreads": args.nthreads,
        "t_synthesis_s": float(np.median(t_syn)),
        "t_analysis_s": float(np.median(t_ana)),
        "t_synthesis_first_s": t_syn_first,
        "t_analysis_first_s": t_ana_first,
        "peak_rss_gib": rss,
        "gpu_peak_gib": gpu_peak,
        "relerr_synthesis": err_syn,
        "relerr_analysis": err_ana,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
    }
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
