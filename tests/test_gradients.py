"""Automated float64 JVP/VJP transpose and central finite-difference gradient gate.

Exercises every differentiable primitive across `narcissus` (`sht` on HEALPix,
Gauss-Legendre, ring-subset, and off-grid points; `lognormal` including
`ensure_positive_definite`; `lensing` including `stream_born_lensing`;
`condition`; `cmb`; `catalog.paint_sources` and `catalog.inject_systematics`;
`theory` analytic, `PowerSpectrumCorrection`, and `cloelib`; and
`transfer.apply` in its expected-weight mode).

For each primitive `f(x) -> y` in float64:
1. Checks the exact JVP / VJP adjoint transpose identity `<JVP(f)(x, dx), dy> == <dx, VJP(f)(x, dy)>`
   on an independent random cotangent `dy` (per-leaf normalized so every output leaf contributes
   equally) to `rtol = 1e-12`, `atol = 1e-14`.
2. Checks the elementwise central finite difference `(f(x + h dx) - f(x - h dx)) / (2 h)` against
   `JVP(f)(x, dx)` in per-leaf-normalized L2 norm to `rtol = 1e-10`.
3. Checks the scalar VJP contraction `<dx, VJP(f)(x, dy_fd)>` against `<FD(f)(x, dx), dy_fd>` on a
   well-conditioned cotangent `dy_fd` to `rtol = 1e-10`, `atol = 1e-12`, with `h` chosen so both
   floating-point roundoff (`~1e-16 * |f| / h`) and truncation (`~h^2 |f'''| / 6`) stay below
   tolerance.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import cmb, condition, lensing, lognormal, sht
from narcissus.galaxies import catalog
from narcissus.observe import transfer

pytestmark = [pytest.mark.decision("end_to_end_studies.autodiff_verification_gate"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)


# @sc [decision:end_to_end_studies.autodiff_verification_gate]
@dataclass(frozen=True)
class GradCase:
    """Single float64 JVP/VJP/FD verification case."""

    fn: Callable[[Any], Any]
    primals: Any
    tangents: Any
    step: float
    rtol_transpose: float = 1e-12
    atol_transpose: float = 1e-14
    rtol_fd: float = 1e-10
    atol_fd: float = 1e-12
    rtol_l2: float = 1e-9


def _tree_dot(a: Any, b: Any) -> float:
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return float(sum(jnp.sum(x * y) for x, y in zip(leaves_a, leaves_b, strict=True)))


def _tree_assert_finite(tree: Any, label: str) -> None:
    for idx, leaf in enumerate(jax.tree_util.tree_leaves(tree)):
        arr = np.asarray(leaf)
        assert np.all(np.isfinite(arr)), f"Non-finite values in {label} leaf {idx}"


def _scale_tangent(rng: np.random.Generator, x: jax.Array, scale: float = 1.0) -> jax.Array:
    """Draw a normalized random direction matching the scale of `x`."""
    arr = np.asarray(x, dtype=np.float64)
    v = rng.standard_normal(arr.shape)
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v = v / norm
    mag = max(float(np.linalg.norm(arr)) / max(math.sqrt(arr.size), 1.0), 1e-3)
    return jnp.asarray(v * (scale * mag), dtype=jnp.float64)


def _random_tree_like(rng: np.random.Generator, tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(rng.standard_normal(np.shape(x)), dtype=jnp.float64), tree
    )


def _toy_shell_cls(n_shells: int, lmax: int, *, ncorr: int | None = None, zero_l01: bool = True) -> np.ndarray:
    """Smooth SPD shell C_ell matrix."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    start = 2 if zero_l01 else 1
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[start:] = 2e-4 / (ell[start:] + 12.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.18 * i
        for j in range(n_shells):
            lag = abs(i - j)
            if ncorr is not None and lag > ncorr:
                continue
            amp_j = 1.0 + 0.18 * j
            corr = np.exp(-0.55 * lag) * np.exp(-lag * ell / (4.0 * max(lmax, 1)))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def _sym_tangent(rng: np.random.Generator, cls_np: np.ndarray, *, zero_l01: bool = True, ncorr: int | None = None) -> jax.Array:
    """Symmetric perturbation on active multipoles and shell lags of a `(S, S, nl)` spectrum matrix."""
    n_shells, _, nl = cls_np.shape
    v = rng.standard_normal(cls_np.shape)
    v = 0.5 * (v + np.swapaxes(v, 0, 1))
    if zero_l01:
        v[:, :, :2] = 0.0
    else:
        v[:, :, :1] = 0.0
    if ncorr is not None:
        for i in range(n_shells):
            for j in range(n_shells):
                if abs(i - j) > ncorr:
                    v[i, j, :] = 0.0
    scale = np.maximum(np.abs(cls_np), 0.0)
    v = v * scale
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v = v / norm * float(np.linalg.norm(cls_np)) * 0.1
    return jnp.asarray(v, dtype=jnp.float64)


def _unit_dir(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0) -> jax.Array:
    v = rng.standard_normal(shape)
    n = float(np.linalg.norm(v))
    return jnp.asarray((v / n) * scale if n > 0.0 else v, dtype=jnp.float64)


def _prop_tangent(rng: np.random.Generator, x: jax.Array, rel_scale: float = 0.05) -> jax.Array:
    """Elementwise-proportional random direction preserving zeros and dynamic range of `x`."""
    arr = np.asarray(x, dtype=np.float64)
    v = rng.standard_normal(arr.shape) * np.abs(arr)
    n = float(np.linalg.norm(v))
    target = float(np.linalg.norm(arr)) * rel_scale
    return jnp.asarray((v / n) * target if n > 0.0 else np.zeros_like(arr), dtype=jnp.float64)


def _zero_spin2_low_ell(real_alm: jax.Array, lmax: int) -> jax.Array:
    """Zero ell < 2 modes on spin-2 `(2, n_real)` real harmonic vectors."""
    alm = sht.real_to_complex_alm(real_alm, lmax)
    ell, _ = sht.alm_ell_m(lmax)
    alm = jnp.where(jnp.asarray(ell)[None, :] >= 2, alm, 0.0)
    return sht.complex_alm_to_real(alm, lmax)


def _case_seed(name: str, salt: int = 0) -> int:
    return (zlib.crc32(name.encode("utf-8")) + salt) % (2**32)


def _build_case(name: str) -> GradCase:
    rng = np.random.default_rng(_case_seed(name))
    nside = 8
    npix = sht.nside2npix(nside)
    lmax = 12
    n_real = (lmax + 1) ** 2
    ntheta, nphi = sht.gl_shape(lmax, oversample=1.25)

    # -----------------------------------------------------------------------
    # 1. sht primitives (HEALPix, rings, GL, off-grid points, harmonic filters)
    # -----------------------------------------------------------------------
    if name == "sht.alm2map[spin=0]":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        fn = lambda x: sht.alm2map(sht.real_to_complex_alm(x, lmax), nside, lmax=lmax, spin=0)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.alm2map[spin=2]":
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.alm2map(sht.real_to_complex_alm(x, lmax), nside, lmax=lmax, spin=2)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_alm2map[spin=0]":
        m0 = jnp.asarray(rng.standard_normal(npix))
        dm = _unit_dir(rng, (npix,))
        fn = lambda m: sht.complex_alm_to_real(sht.adjoint_alm2map(m, lmax, spin=0), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.adjoint_alm2map[spin=2]":
        m0 = jnp.asarray(rng.standard_normal((2, npix)))
        dm = _unit_dir(rng, (2, npix))
        fn = lambda m: sht.complex_alm_to_real(sht.adjoint_alm2map(m, lmax, spin=2), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.map2alm[spin=0,uniform]":
        m0 = jnp.asarray(rng.standard_normal(npix))
        dm = _unit_dir(rng, (npix,))
        fn = lambda m: sht.complex_alm_to_real(sht.map2alm(m, lmax, spin=0, niter=3), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.map2alm[spin=2,weighted]":
        m0 = jnp.asarray(rng.standard_normal((2, npix)))
        dm = _unit_dir(rng, (2, npix))
        w = jnp.asarray((4.0 * math.pi / npix) * (1.0 + 0.05 * rng.standard_normal(npix)))
        fn = lambda m: sht.complex_alm_to_real(sht.map2alm(m, lmax, spin=2, niter=1, weights=w), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.adjoint_map2alm[spin=0]":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        w = jnp.asarray((4.0 * math.pi / npix) * (1.0 + 0.05 * rng.standard_normal(npix)))
        fn = lambda x: sht.adjoint_map2alm(sht.real_to_complex_alm(x, lmax), nside, lmax=lmax, spin=0, niter=2, weights=w)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_map2alm[spin=2]":
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.adjoint_map2alm(sht.real_to_complex_alm(x, lmax), nside, lmax=lmax, spin=2, niter=2)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.alm2map_rings[spin=0]":
        sub = sht.healpix_ring_subset(nside, theta_min=0.0, theta_max=math.pi / 2.0)
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        fn = lambda x: sht.alm2map_rings(
            sht.real_to_complex_alm(x, lmax), sub["theta"], sub["nphi"], sub["phi0"], sub["ringstart"], lmax=lmax, spin=0
        )
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.alm2map_rings[spin=2]":
        sub = sht.healpix_ring_subset(nside, theta_min=0.2, theta_max=2.4)
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.alm2map_rings(
            sht.real_to_complex_alm(x, lmax), sub["theta"], sub["nphi"], sub["phi0"], sub["ringstart"], lmax=lmax, spin=2
        )
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_alm2map_rings[spin=2]":
        sub = sht.healpix_ring_subset(nside, theta_min=0.2, theta_max=2.4)
        m0 = jnp.asarray(rng.standard_normal((2, sub["npix"])))
        dm = _unit_dir(rng, (2, sub["npix"]))
        fn = lambda m: sht.complex_alm_to_real(
            sht.adjoint_alm2map_rings(m, sub["theta"], sub["nphi"], sub["phi0"], sub["ringstart"], lmax, spin=2), lmax
        )
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.alm2map_gl[spin=0]":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        fn = lambda x: sht.alm2map_gl(sht.real_to_complex_alm(x, lmax), lmax=lmax, spin=0, oversample=1.25)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.alm2map_gl[spin=2]":
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.alm2map_gl(sht.real_to_complex_alm(x, lmax), lmax=lmax, spin=2, oversample=1.25)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_alm2map_gl[spin=0]":
        m0 = jnp.asarray(rng.standard_normal((ntheta, nphi)))
        dm = _unit_dir(rng, (ntheta, nphi))
        fn = lambda m: sht.complex_alm_to_real(sht.adjoint_alm2map_gl(m, lmax, spin=0), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.adjoint_alm2map_gl[spin=2]":
        m0 = jnp.asarray(rng.standard_normal((2, ntheta, nphi)))
        dm = _unit_dir(rng, (2, ntheta, nphi))
        fn = lambda m: sht.complex_alm_to_real(sht.adjoint_alm2map_gl(m, lmax, spin=2), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.map2alm_gl[spin=0]":
        m0 = jnp.asarray(rng.standard_normal((ntheta, nphi)))
        dm = _unit_dir(rng, (ntheta, nphi))
        fn = lambda m: sht.complex_alm_to_real(sht.map2alm_gl(m, lmax, spin=0), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.map2alm_gl[spin=2]":
        m0 = jnp.asarray(rng.standard_normal((2, ntheta, nphi)))
        dm = _unit_dir(rng, (2, ntheta, nphi))
        fn = lambda m: sht.complex_alm_to_real(sht.map2alm_gl(m, lmax, spin=2), lmax)
        return GradCase(fn, m0, dm, step=1e-2)

    if name == "sht.adjoint_map2alm_gl[spin=0]":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        fn = lambda x: sht.adjoint_map2alm_gl(sht.real_to_complex_alm(x, lmax), ntheta, nphi, lmax=lmax, spin=0)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_map2alm_gl[spin=2]":
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.adjoint_map2alm_gl(sht.real_to_complex_alm(x, lmax), ntheta, nphi, lmax=lmax, spin=2)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.synthesis_points[spin=0]":
        n_pts = 80
        ra = jnp.asarray(rng.uniform(0.0, 360.0, n_pts))
        dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_pts))))
        x0 = jnp.asarray(rng.standard_normal(n_real))
        dx = _unit_dir(rng, (n_real,))
        fn = lambda x: sht.synthesis_points(sht.real_to_complex_alm(x, lmax), ra, dec, lmax=lmax, spin=0, epsilon=1e-12)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.synthesis_points[spin=2]":
        n_pts = 80
        ra = jnp.asarray(rng.uniform(0.0, 360.0, n_pts))
        dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_pts))))
        x0 = _zero_spin2_low_ell(jnp.asarray(rng.standard_normal((2, n_real))), lmax)
        dx = _zero_spin2_low_ell(_unit_dir(rng, (2, n_real)), lmax)
        fn = lambda x: sht.synthesis_points(sht.real_to_complex_alm(x, lmax), ra, dec, lmax=lmax, spin=2, epsilon=1e-12)
        return GradCase(fn, x0, dx, step=1e-2)

    if name == "sht.adjoint_synthesis_points[spin=2]":
        n_pts = 80
        ra = jnp.asarray(rng.uniform(0.0, 360.0, n_pts))
        dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_pts))))
        v0 = jnp.asarray(rng.standard_normal((2, n_pts)))
        dv = _unit_dir(rng, (2, n_pts))
        fn = lambda v: sht.complex_alm_to_real(
            sht.adjoint_synthesis_points(v, ra, dec, lmax=lmax, spin=2, epsilon=1e-12), lmax
        )
        return GradCase(fn, v0, dv, step=1e-2)

    if name == "sht.almxfl":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        fl0 = jnp.asarray(rng.uniform(0.5, 1.5, lmax + 1))
        dx = _unit_dir(rng, (n_real,))
        dfl = _unit_dir(rng, (lmax + 1,))
        fn = lambda p: sht.complex_alm_to_real(sht.almxfl(sht.real_to_complex_alm(p[0], lmax), p[1], lmax=lmax), lmax)
        return GradCase(fn, (x0, fl0), (dx, dfl), step=1e-4)

    if name == "sht.cosine_taper":
        lmax_t = 32
        nr_t = (lmax_t + 1) ** 2
        x0 = jnp.asarray(rng.standard_normal(nr_t))
        lc0 = jnp.asarray(24.3)
        lw0 = jnp.asarray(9.7)
        dx = _unit_dir(rng, (nr_t,))
        dlc = jnp.asarray(0.4)
        dlw = jnp.asarray(-0.5)
        fn = lambda p: sht.complex_alm_to_real(
            sht.cosine_taper(sht.real_to_complex_alm(p[0], lmax_t), 2, p[1], p[2], lmax=lmax_t), lmax_t
        )
        return GradCase(fn, (x0, lc0, lw0), (dx, dlc, dlw), step=5e-5)

    if name == "sht.alm2cl":
        x1 = jnp.asarray(rng.standard_normal(n_real))
        x2 = jnp.asarray(rng.standard_normal(n_real))
        dx1 = _unit_dir(rng, (n_real,))
        dx2 = _unit_dir(rng, (n_real,))
        fn = lambda p: (
            sht.alm2cl(sht.real_to_complex_alm(p[0], lmax), lmax=lmax),
            sht.alm2cl(sht.real_to_complex_alm(p[0], lmax), sht.real_to_complex_alm(p[1], lmax), lmax=lmax),
        )
        return GradCase(fn, (x1, x2), (dx1, dx2), step=1e-4)

    # -----------------------------------------------------------------------
    # 2. lognormal primitives
    # -----------------------------------------------------------------------
    if name == "lognormal.cl2corr_corr2cl_cl2var":
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl0 = jnp.asarray(np.where(ell >= 1, 3e-4 / (ell + 10.0) ** 1.3, 0.0))
        dcl = _unit_dir(rng, (lmax + 1,), scale=1e-4)
        fn = lambda c: (lognormal.cl2corr(c), lognormal.corr2cl(lognormal.cl2corr(c)), lognormal.cl2var(c))
        return GradCase(fn, cl0, dcl, step=1e-2)

    if name == "lognormal.gaussian_to_lognormal_spectrum":
        ell = np.arange(lmax + 1, dtype=np.float64)
        gl0 = jnp.asarray(np.where(ell >= 1, 3e-4 / (ell + 10.0) ** 1.3, 0.0))
        s1_0, s2_0 = jnp.asarray(0.95), jnp.asarray(1.15)
        dgl = _unit_dir(rng, (lmax + 1,), scale=1e-4)
        fn = lambda p: lognormal.gaussian_to_lognormal_spectrum(p[0], p[1], p[2])
        return GradCase(fn, (gl0, s1_0, s2_0), (dgl, jnp.asarray(0.2), jnp.asarray(-0.15)), step=1e-5)

    if name == "lognormal.solve_gaussian_spectrum":
        lmax_s = 24
        ell = np.arange(lmax_s + 1, dtype=np.float64)
        cl0 = jnp.asarray(np.where(ell >= 1, 3e-4 / (ell + 10.0) ** 1.3, 0.0))
        s1_0, s2_0 = jnp.asarray(1.1), jnp.asarray(0.9)
        dcl = _unit_dir(rng, (lmax_s + 1,), scale=5e-5)
        dcl = dcl.at[0].set(0.0)
        fn = lambda p: lognormal.solve_gaussian_spectrum(p[0], p[1], p[2], cltol=1e-14, maxiter=40)
        return GradCase(fn, (cl0, s1_0, s2_0), (dcl, jnp.asarray(0.1), jnp.asarray(-0.1)), step=2e-5)

    if name == "lognormal.solve_gaussian_spectra":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=1, zero_l01=False)
        cls0 = jnp.asarray(cls_np)
        sh0 = jnp.asarray([0.9, 1.0, 1.15], dtype=jnp.float64)
        dcls = _sym_tangent(rng, cls_np, zero_l01=False, ncorr=1)
        dsh = _unit_dir(rng, (n_s,), scale=0.1)
        fn = lambda p: lognormal.solve_gaussian_spectra(p[0], shifts=p[1], ncorr=1, cltol=1e-14, maxiter=40)
        return GradCase(fn, (cls0, sh0), (dcls, dsh), step=5e-5)

    if name == "lognormal.solve_gaussian_spectra[hybrid]":
        n_s, l_cut = 4, 6
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=None, zero_l01=False)
        ell = np.arange(lmax + 1, dtype=np.float64)
        for i in range(n_s):
            for j in range(n_s):
                if abs(i - j) > 1:
                    cls_np[i, j] = np.where((ell >= 1) & (ell < l_cut), -0.02 * cls_np[i, j], 0.0)
        cls0 = jnp.asarray(cls_np)
        sh0 = jnp.asarray([0.9, 1.0, 1.05, 1.15], dtype=jnp.float64)
        dcls = _sym_tangent(rng, cls_np, zero_l01=False)
        dsh = _unit_dir(rng, (n_s,), scale=0.1)
        fn = lambda p: lognormal.solve_gaussian_spectra(
            p[0], shifts=p[1], ncorr=1, ncorr_full_below_ell=l_cut, cltol=1e-14, maxiter=40
        )
        return GradCase(fn, (cls0, sh0), (dcls, dsh), step=5e-5)

    if name == "lognormal.ensure_positive_definite":
        # 3 shells where ell=3 violates CORRELATION_FLOOR while ell=1,2 are valid
        auto = np.array([0.0, 1.0, 2.0, 3.0, 2.5], dtype=np.float64)
        nbr = auto * np.array([0.0, 0.3, 0.35, 0.9, 0.85], dtype=np.float64)
        gls_np = np.zeros((3, 3, 5), dtype=np.float64)
        for i in range(3):
            gls_np[i, i] = auto
        gls_np[0, 1] = gls_np[1, 0] = nbr
        gls_np[1, 2] = gls_np[2, 1] = nbr
        gls0 = jnp.asarray(gls_np)
        v = rng.standard_normal(gls_np.shape)
        v = 0.5 * (v + np.swapaxes(v, 0, 1))
        v[:, :, 0] = 0.0
        v = v / float(np.linalg.norm(v))
        fn = lambda x: lognormal.ensure_positive_definite(x)
        return GradCase(fn, gls0, jnp.asarray(v), step=5e-5)

    if name == "lognormal.iternorm_weights":
        cls_np = _toy_shell_cls(4, lmax, ncorr=2)
        gls0 = jnp.asarray(cls_np)
        dgls = _sym_tangent(rng, cls_np, ncorr=2)
        fn = lambda g: tuple(lognormal.iternorm_weights(g, ncorr=2))
        return GradCase(fn, gls0, dgls, step=1e-5)

    if name == "lognormal.correlate_latents[cholesky]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        dgls = _sym_tangent(rng, cls_np)
        dz = _unit_dir(rng, (n_s, n_real))
        fn = lambda p: sht.complex_alm_to_real(lognormal.correlate_latents(p[0], p[1], lmax=lmax, ncorr=None), lmax)
        return GradCase(fn, (gls0, z0), (dgls, dz), step=2e-5)

    if name == "lognormal.correlate_latents[iternorm]":
        n_s = 4
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=2)
        gls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        dgls = _sym_tangent(rng, cls_np, ncorr=2)
        dz = _unit_dir(rng, (n_s, n_real))
        fn = lambda p: sht.complex_alm_to_real(lognormal.correlate_latents(p[0], p[1], lmax=lmax, ncorr=2), lmax)
        return GradCase(fn, (gls0, z0), (dgls, dz), step=5e-5)

    if name == "lognormal.correlate_latents[hybrid]":
        n_s, l_cut = 4, 6
        cls_np = _toy_shell_cls(n_s, lmax)
        ell = np.arange(lmax + 1, dtype=np.float64)
        for i in range(n_s):
            for j in range(n_s):
                if abs(i - j) > 1:
                    cls_np[i, j] = np.where((ell >= 2) & (ell < l_cut), -0.02 * cls_np[i, j], 0.0)
        gls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        dgls = _sym_tangent(rng, cls_np)
        dz = _unit_dir(rng, (n_s, n_real))
        fn = lambda p: sht.complex_alm_to_real(
            lognormal.correlate_latents(p[0], p[1], lmax=lmax, ncorr=1, ncorr_full_below_ell=l_cut), lmax
        )
        return GradCase(fn, (gls0, z0), (dgls, dz), step=2e-5)

    if name == "lognormal.gaussian_alms_to_lognormal_shells[healpix]":
        n_s = 3
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((n_s, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64)
        fn = lambda p: lognormal.gaussian_alms_to_lognormal_shells(
            sht.real_to_complex_alm(p[0], lmax), p[1], nside, lmax=lmax, shifts=p[2], grid="healpix"
        )
        return GradCase(fn, (a_r0, var0, sh0), (_unit_dir(rng, (n_s, n_real), 0.1), _unit_dir(rng, (n_s,), 0.01), _unit_dir(rng, (n_s,), 0.1)), step=1e-4)

    if name == "lognormal.gaussian_alms_to_lognormal_shells[GL]":
        n_s = 3
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((n_s, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64)
        fn = lambda p: lognormal.gaussian_alms_to_lognormal_shells(
            sht.real_to_complex_alm(p[0], lmax), p[1], lmax=lmax, shifts=p[2], grid="GL", gl_oversample=1.25
        )
        return GradCase(fn, (a_r0, var0, sh0), (_unit_dir(rng, (n_s, n_real), 0.1), _unit_dir(rng, (n_s,), 0.01), _unit_dir(rng, (n_s,), 0.1)), step=1e-4)

    if name == "lognormal.lognormal_shells[healpix]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=1, zero_l01=False)
        cls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        sh0 = jnp.asarray([0.95, 1.0, 1.05], dtype=jnp.float64)
        fn = lambda p: lognormal.lognormal_shells(
            p[0], p[1], nside, shifts=p[2], lmax=lmax, ncorr=1, cltol=1e-14, maxiter=40, grid="healpix"
        )
        return GradCase(fn, (cls0, z0, sh0), (_sym_tangent(rng, cls_np, zero_l01=False, ncorr=1) * 0.5, _unit_dir(rng, (n_s, n_real), 1.5), _unit_dir(rng, (n_s,), 0.05)), step=5e-5)

    if name == "lognormal.lognormal_shells[GL]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=None, zero_l01=False)
        cls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        sh0 = jnp.asarray([0.95, 1.0, 1.05], dtype=jnp.float64)
        fn = lambda p: lognormal.lognormal_shells(
            p[0], p[1], shifts=p[2], lmax=lmax, ncorr=None, cltol=1e-14, maxiter=40, grid="GL", gl_oversample=1.25
        )
        return GradCase(fn, (cls0, z0, sh0), (_sym_tangent(rng, cls_np, zero_l01=False) * 0.5, _unit_dir(rng, (n_s, n_real), 1.5), _unit_dir(rng, (n_s,), 0.05)), step=5e-5)

    if name in ("lognormal.lognormal_shells[gen_lmax,healpix]", "lognormal.lognormal_shells[gen_lmax,GL]"):
        n_s, l_out, l_gen, l_cut = 3, 8, 12, 5
        n_real_gen = (l_gen + 1) ** 2
        grid_mode = "healpix" if name.endswith("healpix]") else "GL"
        cls_np = _toy_shell_cls(n_s, l_gen, ncorr=None, zero_l01=False)
        ell = np.arange(l_gen + 1, dtype=np.float64)
        for i in range(n_s):
            for j in range(n_s):
                if abs(i - j) > 1:
                    cls_np[i, j] = np.where((ell >= 1) & (ell < l_cut), -0.02 * cls_np[i, j], 0.0)
        cls0 = jnp.asarray(cls_np)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real_gen)))
        sh0 = jnp.asarray([0.95, 1.0, 1.05], dtype=jnp.float64)
        fn = lambda p: lognormal.lognormal_shells(
            p[0], p[1], nside, shifts=p[2], lmax=l_out, gen_lmax=l_gen,
            ncorr=1, ncorr_full_below_ell=l_cut, cltol=1e-14, maxiter=40, grid=grid_mode,
        )
        return GradCase(fn, (cls0, z0, sh0), (_sym_tangent(rng, cls_np, zero_l01=False) * 0.5, _unit_dir(rng, (n_s, n_real_gen), 1.5), _unit_dir(rng, (n_s,), 0.05)), step=5e-5)

    # -----------------------------------------------------------------------
    # 3. lensing primitives (Born, streaming Born, Kaiser-Squires, kappa->shear)
    # -----------------------------------------------------------------------
    z_eff0 = jnp.asarray([0.2, 0.5, 0.85, 1.3], dtype=jnp.float64)
    w_lens0 = jnp.asarray([0.25, 0.3, 0.35, 0.4], dtype=jnp.float64)
    om0 = jnp.asarray(0.315, dtype=jnp.float64)
    ok0 = jnp.asarray(0.01, dtype=jnp.float64)
    chi0, h0 = lensing.flat_lcdm_background(z_eff0, om0, omega_r0=9.2e-5)
    chi_cmb0, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0, omega_r0=9.2e-5)
    nz_w0 = jnp.asarray([[0.0, 0.25, 0.5, 0.25], [0.0, 0.0, 0.35, 0.65]], dtype=jnp.float64)

    if name == "lensing.shell_lensing_weight":
        za0 = jnp.linspace(0.2, 0.6, 9)
        wa0 = jnp.asarray([0.0, 0.2, 0.5, 0.8, 1.0, 0.85, 0.55, 0.25, 0.0])
        ze0 = jnp.asarray(0.39)  # interior away from grid knots
        dza = _unit_dir(rng, za0.shape, 0.01)
        dwa = _unit_dir(rng, wa0.shape, 0.05)
        fn = lambda p: lensing.shell_lensing_weight(p[0], p[1], p[2])
        return GradCase(fn, (za0, wa0, ze0), (dza, dwa, jnp.asarray(0.005)), step=1e-4)

    if name == "lensing.flat_lcdm_background":
        z0 = jnp.asarray([0.1, 0.6, 2.5, 1090.0])
        p0 = (z0, jnp.asarray(0.315), jnp.asarray(0.6849), jnp.asarray(9.2e-5))
        dp = (_unit_dir(rng, (4,), 0.02), jnp.asarray(0.05), jnp.asarray(-0.04), jnp.asarray(1e-5))
        fn = lambda p: lensing.flat_lcdm_background(p[0], p[1], omega_de0=p[2], omega_r0=p[3])
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_recurrence_coeffs":
        p0 = (z_eff0, w_lens0, chi0, h0, om0, ok0)
        dp = (
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
        )
        fn = lambda p: lensing.born_recurrence_coeffs(p[0], p[1], p[2], p[3], p[4], omega_k0=p[5])
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_convergence":
        d0 = jnp.asarray(0.2 * rng.standard_normal((4, npix)))
        p0 = (d0, z_eff0, w_lens0, chi0, h0, om0, ok0)
        dp = (
            _unit_dir(rng, (4, npix), 0.2),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
        )
        fn = lambda p: lensing.born_convergence(p[0], p[1], p[2], p[3], p[4], p[5], omega_k0=p[6])
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "lensing.born_weights_matrix_and_source_cmb":
        p0 = (nz_w0, z_eff0, w_lens0, chi0, h0, chi_cmb0, om0, ok0)
        dp = (
            _unit_dir(rng, nz_w0.shape, 0.05),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            _unit_dir(rng, (4,), 0.02),
            jnp.asarray(0.05),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
        )
        fn = lambda p: (
            lensing.born_weights_matrix(p[1], p[2], p[3], p[4], p[6], omega_k0=p[7]),
            lensing.born_source_weights(p[0], p[1], p[2], p[3], p[4], p[6], omega_k0=p[7]),
            lensing.born_cmb_weights(p[1], p[2], p[3], p[4], p[5], p[6], omega_k0=p[7]),
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.shell_cells":
        return GradCase(lensing.shell_cells, chi0, _unit_dir(rng, (4,), 0.02), step=1e-2)

    if name == "lensing.born_quadrature_weights":
        edges0 = lensing.shell_cells(chi0)
        chi_s0 = jnp.asarray([
            0.5 * float(edges0[1]),
            0.5 * float(edges0[1] + edges0[2]),
            0.5 * float(edges0[2] + edges0[3]),
            0.5 * float(edges0[3] + edges0[4]),
            float(chi_cmb0),
        ])
        p0 = (chi_s0, z_eff0, chi0, h0, om0, ok0, edges0)
        dp = (
            _unit_dir(rng, chi_s0.shape, 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
            _unit_dir(rng, edges0.shape, 0.01).at[0].set(0.0),
        )
        fn = lambda p: lensing.born_quadrature_weights(
            p[0], p[1], p[2], p[3], p[4], omega_k0=p[5], chi_edges=p[6]
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_weights[point]":
        chi_s0 = jnp.asarray([0.5 * float(chi0[0] + chi0[1]), 0.5 * float(chi0[2] + chi0[3]), float(chi_cmb0)])
        p0 = (chi_s0, z_eff0, w_lens0, chi0, h0, om0, ok0)
        dp = (
            _unit_dir(rng, chi_s0.shape, 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
        )
        fn = lambda p: lensing.born_weights(
            p[0], p[1], p[2], p[3], p[4], p[5], omega_k0=p[6], quadrature=False
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_source_weights[chi_sources]":
        edges0 = lensing.shell_cells(chi0)
        chi_s0 = jnp.asarray([
            0.4 * float(edges0[1]),
            0.3 * float(edges0[1]) + 0.7 * float(edges0[2]),
            0.5 * float(edges0[2] + edges0[3]),
            0.6 * float(edges0[3]) + 0.4 * float(edges0[4]),
            float(edges0[4]) + 0.15,
        ])
        nz_s0 = jnp.asarray([[0.1, 0.35, 0.35, 0.15, 0.05], [0.05, 0.1, 0.25, 0.35, 0.25]], dtype=jnp.float64)
        p0 = (nz_s0, chi_s0, z_eff0, chi0, h0, om0, ok0, edges0)
        dp = (
            _unit_dir(rng, nz_s0.shape, 0.04),
            _unit_dir(rng, chi_s0.shape, 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, (4,), 0.01),
            jnp.asarray(0.03),
            jnp.asarray(0.005),
            _unit_dir(rng, edges0.shape, 0.01).at[0].set(0.0),
        )
        fn = lambda p: lensing.born_source_weights(
            p[0], p[2], w_lens0, p[3], p[4], p[5], omega_k0=p[6], chi_sources=p[1], chi_edges=p[7]
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_cmb_convergence[healpix]":
        d0 = jnp.asarray(0.2 * rng.standard_normal((4, npix)))
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (d0, om0, cl_t0, zt0)
        dp = (_unit_dir(rng, (4, npix), 0.2), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        fn = lambda p: lensing.born_cmb_convergence(
            p[0], z_eff0, w_lens0, chi0, h0, chi_cmb0, p[1], cl_tail=p[2], tail_latents=p[3], lmax=lmax
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_cmb_convergence[GL]":
        d0 = jnp.asarray(0.2 * rng.standard_normal((4, ntheta, nphi)))
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (d0, om0, cl_t0, zt0)
        dp = (_unit_dir(rng, (4, ntheta, nphi), 0.2), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        fn = lambda p: lensing.born_cmb_convergence(
            p[0], z_eff0, w_lens0, chi0, h0, chi_cmb0, p[1], cl_tail=p[2], tail_latents=p[3], lmax=lmax
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_lensing[healpix]":
        d0 = jnp.asarray(0.2 * rng.standard_normal((4, npix)))
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (d0, nz_w0, om0, cl_t0, zt0)
        dp = (_unit_dir(rng, (4, npix), 0.2), _unit_dir(rng, nz_w0.shape, 0.05), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        def fn(p):
            r = lensing.born_lensing(
                p[0], z_eff0, w_lens0, chi0, h0, p[2], nz_weights=p[1], chi_cmb=chi_cmb0, cl_tail=p[3], tail_latents=p[4], lmax=lmax, return_shells=True
            )
            return (r.kappa_shells, r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.born_lensing[GL,return_shells=False]":
        d0 = jnp.asarray(0.2 * rng.standard_normal((4, ntheta, nphi)))
        p0 = (d0, nz_w0, om0)
        dp = (_unit_dir(rng, (4, ntheta, nphi), 0.2), _unit_dir(rng, nz_w0.shape, 0.05), jnp.asarray(0.03))
        def fn(p):
            r = lensing.born_lensing(
                p[0], z_eff0, w_lens0, chi0, h0, p[2], nz_weights=p[1], chi_cmb=chi_cmb0, return_shells=False
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_convergence[healpix]":
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        w0 = jnp.asarray([[0.1, 0.3, 0.4, 0.2], [0.0, 0.2, 0.5, 0.3]], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.05, 1.1], dtype=jnp.float64)
        p0 = (a_r0, var0, w0, sh0)
        dp = (_unit_dir(rng, (4, n_real), 0.1), _unit_dir(rng, (4,), 0.01), _unit_dir(rng, (2, 4), 0.05), _unit_dir(rng, (4,), 0.05))
        fn = lambda p: lensing.stream_born_convergence(
            sht.real_to_complex_alm(p[0], lmax), p[1], p[2], nside=nside, lmax=lmax, shifts=p[3], grid="healpix", checkpoint=True
        )
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "lensing.stream_born_convergence[GL]":
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        w0 = jnp.asarray([0.1, 0.3, 0.4, 0.2], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.05, 1.1], dtype=jnp.float64)
        p0 = (a_r0, var0, w0, sh0)
        dp = (_unit_dir(rng, (4, n_real), 0.1), _unit_dir(rng, (4,), 0.01), _unit_dir(rng, (4,), 0.05), _unit_dir(rng, (4,), 0.05))
        fn = lambda p: lensing.stream_born_convergence(
            sht.real_to_complex_alm(p[0], lmax), p[1], p[2], lmax=lmax, shifts=p[3], grid="GL", gl_oversample=1.25, checkpoint=True
        )
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "lensing.stream_born_lensing[healpix]":
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (a_r0, var0, nz_w0, om0, cl_t0, zt0)
        dp = (_unit_dir(rng, (4, n_real), 0.1), _unit_dir(rng, (4,), 0.01), _unit_dir(rng, nz_w0.shape, 0.05), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        def fn(p):
            r = lensing.stream_born_lensing(
                sht.real_to_complex_alm(p[0], lmax), p[1], z_eff0, w_lens0, chi0, h0, p[3],
                nside=nside, lmax=lmax, grid="healpix", nz_weights=p[2], chi_cmb=chi_cmb0, cl_tail=p[4], tail_latents=p[5], checkpoint=True,
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_lensing[GL]":
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, n_real)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (a_r0, var0, nz_w0, om0, cl_t0, zt0)
        dp = (_unit_dir(rng, (4, n_real), 0.1), _unit_dir(rng, (4,), 0.01), _unit_dir(rng, nz_w0.shape, 0.05), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        def fn(p):
            r = lensing.stream_born_lensing(
                sht.real_to_complex_alm(p[0], lmax), p[1], z_eff0, w_lens0, chi0, h0, p[3],
                lmax=lmax, grid="GL", gl_oversample=1.25, nz_weights=p[2], chi_cmb=chi_cmb0, cl_tail=p[4], tail_latents=p[5], checkpoint=True,
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_convergence[gen_lmax,healpix]":
        l_out, l_gen = 8, 12
        nr_gen = (l_gen + 1) ** 2
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, nr_gen)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        w0 = jnp.asarray([[0.1, 0.3, 0.4, 0.2], [0.0, 0.2, 0.5, 0.3]], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.05, 1.1], dtype=jnp.float64)
        p0 = (a_r0, var0, w0, sh0)
        dp = (_unit_dir(rng, (4, nr_gen), 0.1), _unit_dir(rng, (4,), 0.01), _unit_dir(rng, (2, 4), 0.05), _unit_dir(rng, (4,), 0.05))
        fn = lambda p: lensing.stream_born_convergence(
            sht.real_to_complex_alm(p[0], l_gen), p[1], p[2], nside=nside, lmax=l_out, shifts=p[3], grid="healpix", checkpoint=True
        )
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "lensing.stream_born_lensing[gen_lmax,GL,power_matched_tail]":
        l_out, l_gen, l_cut = 8, 12, 5
        nr_gen, nr_out = (l_gen + 1) ** 2, (l_out + 1) ** 2
        a_r0 = jnp.asarray(0.05 * rng.standard_normal((4, nr_gen)))
        var0 = jnp.asarray([0.02, 0.03, 0.025, 0.02], dtype=jnp.float64)
        cls_np = _toy_shell_cls(4, l_out)
        w_cmb_ref = np.asarray(lensing.born_cmb_weights(z_eff0, w_lens0, chi0, h0, chi_cmb0, om0))
        cl_sh = np.einsum("i,j,ijl->l", w_cmb_ref, w_cmb_ref, cls_np)
        ell_out = np.arange(l_out + 1, dtype=np.float64)
        cl_full0 = jnp.asarray(np.where(ell_out >= 2, 1.8 * cl_sh, -1e-6))
        zt0 = jnp.asarray(rng.standard_normal(nr_out))
        edges0 = lensing.shell_cells(chi0)
        chi_s0 = jnp.asarray([0.5 * float(edges0[1] + edges0[2]), 0.5 * float(edges0[2] + edges0[3]), 0.5 * float(edges0[3] + edges0[4])])
        nz_s0 = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.4, 0.5]], dtype=jnp.float64)
        p0 = (a_r0, var0, nz_s0, chi_s0, om0, cl_full0, jnp.asarray(cls_np), zt0)
        dp = (
            _unit_dir(rng, (4, nr_gen), 0.1),
            _unit_dir(rng, (4,), 0.01),
            _unit_dir(rng, nz_s0.shape, 0.04),
            _unit_dir(rng, chi_s0.shape, 0.01),
            jnp.asarray(0.03),
            _prop_tangent(rng, jnp.where(ell_out >= 2, cl_full0, 0.0), 0.05),
            _sym_tangent(rng, cls_np),
            _unit_dir(rng, (nr_out,), 0.5),
        )
        def fn(p):
            r = lensing.stream_born_lensing(
                sht.real_to_complex_alm(p[0], l_gen), p[1], z_eff0, w_lens0, chi0, h0, p[4],
                lmax=l_out, grid="GL", chi_sources=p[3], nz_weights=p[2], chi_cmb=chi_cmb0,
                cl_cmb_full=p[5], shell_cls=p[6], ncorr=1, ncorr_full_below_ell=l_cut,
                tail_latents=p[7], checkpoint=True,
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_convergence_from_key[GL,hybrid]":
        l_cut = 5
        gls_np = _toy_shell_cls(4, lmax)
        w0 = jnp.asarray([[0.1, 0.3, 0.4, 0.2], [0.0, 0.2, 0.5, 0.3]], dtype=jnp.float64)
        sh0 = jnp.asarray([0.9, 1.0, 1.05, 1.1], dtype=jnp.float64)
        p0 = (jnp.asarray(gls_np), w0, sh0)
        dp = (_sym_tangent(rng, gls_np), _unit_dir(rng, (2, 4), 0.05), _unit_dir(rng, (4,), 0.05))
        key = jax.random.PRNGKey(404)
        fn = lambda p: lensing.stream_born_convergence_from_key(
            p[0], key, p[1], ncorr=1, ncorr_full_below_ell=l_cut,
            lmax=lmax, shifts=p[2], grid="GL", gl_oversample=1.25, checkpoint=True,
        )
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_lensing_from_key[healpix,banded]":
        gls_np = _toy_shell_cls(4, lmax, ncorr=2)
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_t0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        zt0 = jnp.asarray(rng.standard_normal(n_real))
        dcl_t = _prop_tangent(rng, cl_t0, 0.05)
        p0 = (jnp.asarray(gls_np), nz_w0, om0, cl_t0, zt0)
        dp = (_sym_tangent(rng, gls_np, ncorr=2), _unit_dir(rng, nz_w0.shape, 0.05), jnp.asarray(0.03), dcl_t, _unit_dir(rng, (n_real,), 0.5))
        key = jax.random.PRNGKey(505)
        def fn(p):
            r = lensing.stream_born_lensing_from_key(
                p[0], key, z_eff0, w_lens0, chi0, h0, p[2],
                ncorr=2, nside=nside, lmax=lmax, grid="healpix", quadrature=False,
                nz_weights=p[1], chi_cmb=chi_cmb0, cl_tail=p[3], tail_latents=p[4], checkpoint=True,
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.stream_born_lensing_from_key[gen_lmax,GL,hybrid,power_matched_tail]":
        l_out, l_gen, l_cut = 8, 12, 5
        nr_out = (l_out + 1) ** 2
        gls_np = _toy_shell_cls(4, l_gen)
        cls_np = _toy_shell_cls(4, l_out)
        w_cmb_ref = np.asarray(lensing.born_cmb_weights(z_eff0, w_lens0, chi0, h0, chi_cmb0, om0))
        cl_sh = np.einsum("i,j,ijl->l", w_cmb_ref, w_cmb_ref, cls_np)
        ell_out = np.arange(l_out + 1, dtype=np.float64)
        cl_full0 = jnp.asarray(np.where(ell_out >= 2, 1.8 * cl_sh, -1e-6))
        zt0 = jnp.asarray(rng.standard_normal(nr_out))
        edges0 = lensing.shell_cells(chi0)
        chi_s0 = jnp.asarray([0.5 * float(edges0[1] + edges0[2]), 0.5 * float(edges0[2] + edges0[3]), 0.5 * float(edges0[3] + edges0[4])])
        nz_s0 = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.4, 0.5]], dtype=jnp.float64)
        p0 = (jnp.asarray(gls_np), nz_s0, chi_s0, om0, cl_full0, jnp.asarray(cls_np), zt0)
        dp = (
            _sym_tangent(rng, gls_np),
            _unit_dir(rng, nz_s0.shape, 0.04),
            _unit_dir(rng, chi_s0.shape, 0.01),
            jnp.asarray(0.03),
            _prop_tangent(rng, jnp.where(ell_out >= 2, cl_full0, 0.0), 0.05),
            _sym_tangent(rng, cls_np),
            _unit_dir(rng, (nr_out,), 0.5),
        )
        key = jax.random.PRNGKey(606)
        def fn(p):
            r = lensing.stream_born_lensing_from_key(
                p[0], key, z_eff0, w_lens0, chi0, h0, p[3],
                ncorr=1, ncorr_full_below_ell=l_cut,
                lmax=l_out, grid="GL", chi_sources=p[2], nz_weights=p[1], chi_cmb=chi_cmb0,
                cl_cmb_full=p[4], shell_cls=p[5], tail_latents=p[6], checkpoint=True,
            )
            return (r.kappa_sources, r.kappa_cmb)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "lensing.kappa_alm_to_shear_alm":
        x0 = jnp.asarray(rng.standard_normal(n_real))
        pwr0 = jnp.asarray(rng.uniform(0.9, 1.1, lmax + 1))
        fn = lambda p: sht.complex_alm_to_real(
            lensing.kappa_alm_to_shear_alm(sht.real_to_complex_alm(p[0], lmax), lmax=lmax, pixwin_ratio=p[1]), lmax
        )
        return GradCase(fn, (x0, pwr0), (_unit_dir(rng, (n_real,)), _unit_dir(rng, (lmax + 1,), 0.1)), step=1e-4)

    if name == "lensing.kappa_to_shear[healpix]":
        k0 = jnp.asarray(rng.standard_normal(npix))
        dk = _unit_dir(rng, (npix,))
        fn = lambda k: (
            sht.complex_alm_to_real(lensing.kappa_to_alm(k, lmax=lmax, niter=2, weights="uniform"), lmax),
            lensing.kappa_to_shear(k, lmax=lmax, niter=2, weights="uniform"),
        )
        return GradCase(fn, k0, dk, step=1e-2)

    if name == "lensing.kappa_to_shear[GL]":
        k0 = jnp.asarray(rng.standard_normal((ntheta, nphi)))
        dk = _unit_dir(rng, (ntheta, nphi))
        fn = lambda k: (
            sht.complex_alm_to_real(lensing.kappa_to_shear_alm(k, lmax=lmax), lmax),
            lensing.kappa_to_shear(k, lmax=lmax),
            lensing.kappa_to_shear(k, lmax=lmax, nside=nside),
        )
        return GradCase(fn, k0, dk, step=1e-2)

    # -----------------------------------------------------------------------
    # 4. condition primitives
    # -----------------------------------------------------------------------
    if name == "condition.min_norm_cross_cov[solve]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        w0 = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.3, 0.6]], dtype=jnp.float64)
        bw = np.array([0.2, 0.35, 0.45], dtype=np.float64)
        t0 = jnp.asarray(np.einsum("ks,srl,r->kl", np.asarray(w0), cls_np, bw))
        dt = _prop_tangent(rng, t0, 0.05)
        p0 = (gls0, w0, t0)
        dp = (_sym_tangent(rng, cls_np), _unit_dir(rng, w0.shape, 0.05), dt)
        fn = lambda p: condition.min_norm_cross_cov(p[0], p[1], p[2], return_projection=True)
        return GradCase(fn, p0, dp, step=3e-5)

    if name == "condition.min_norm_cross_cov[pinv]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        w0 = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.3, 0.6]], dtype=jnp.float64)
        bw = np.array([0.2, 0.35, 0.45], dtype=np.float64)
        t0 = jnp.asarray(np.einsum("ks,srl,r->kl", np.asarray(w0), cls_np, bw))
        dt = _prop_tangent(rng, t0, 0.05)
        p0 = (gls0, w0, t0)
        dp = (_sym_tangent(rng, cls_np), _unit_dir(rng, w0.shape, 0.05), dt)
        fn = lambda p: condition.min_norm_cross_cov(p[0], p[1], p[2], eigenvalue_rtol=1e-12, return_projection=True)
        return GradCase(fn, p0, dp, step=3e-5)

    if name == "condition.min_norm_cross_cov[pinv,rank_deficient]":
        # Collinear 2x3 observable rows so A C_l A^T is rank-1 (out of 2) at all ell >= 2
        # and target_cross has a non-zero nullspace residual, exercising all 3 Golub-Pereyra terms.
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        w_row0 = jnp.asarray([0.5, 0.35, 0.15], dtype=jnp.float64)
        ratio0 = jnp.asarray(1.6, dtype=jnp.float64)
        bw1 = np.array([0.2, 0.35, 0.45], dtype=np.float64)
        bw2 = np.array([0.5, 0.25, 0.25], dtype=np.float64)
        t0 = jnp.asarray(np.stack([
            np.einsum("s,srl,r->l", np.asarray(w_row0), cls_np, bw1),
            np.einsum("s,srl,r->l", np.asarray(w_row0), cls_np, bw2) * 1.4,
        ]))
        p0 = (gls0, w_row0, ratio0, t0)
        dp = (_sym_tangent(rng, cls_np), _unit_dir(rng, (n_s,), 0.04), jnp.asarray(0.05), _prop_tangent(rng, t0, 0.05))
        def fn(p):
            w_mat = jnp.stack([p[1], p[2] * p[1]], axis=0)
            return condition.min_norm_cross_cov(p[0], w_mat, p[3], eigenvalue_rtol=1e-10, return_projection=True)
        return GradCase(fn, p0, dp, step=3e-5)

    if name == "condition.condition_hr_operators[linear]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        w0 = jnp.asarray([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]], dtype=jnp.float64)
        ell = np.arange(lmax + 1, dtype=np.float64)
        n0 = jnp.asarray(np.where(ell >= 2, np.stack([2e-6 * (1.0 + 0.05 * ell), 3e-6 * (1.0 + 0.03 * ell)]), 0.0))
        dn = _prop_tangent(rng, n0, 0.05)
        p0 = (gls0, w0, n0)
        dp = (_sym_tangent(rng, cls_np), _unit_dir(rng, w0.shape, 0.05), dn)
        def fn(p):
            ops = condition.condition_hr_operators(p[0], obs_weights=p[1], noise_cov=p[2], lmin=2, lmax_cond=lmax - 2)
            return (ops.gain, ops.cond_cov, ops.projection, ops.residual_cov, ops.f_pre, ops.f_cond)
        return GradCase(fn, p0, dp, step=5e-5)

    if name == "condition.condition_hr_operators[external,cap]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        w_ext = np.array([0.4, 0.35, 0.25], dtype=np.float64)
        c_ad0 = np.einsum("srl,r->sl", cls_np, w_ext)
        # Inflate ell=2,3 so f_cond_cap=0.90 is strictly active there and inactive for ell >= 4
        c_ad0[:, 2:4] *= 1.4
        c_obs0 = np.einsum("s,srl,r->l", w_ext, cls_np, w_ext) * 1.6
        dc_ad = _prop_tangent(rng, jnp.asarray(c_ad0), 0.05)
        dc_obs = _prop_tangent(rng, jnp.asarray(c_obs0), 0.05)
        p0 = (gls0, jnp.asarray(c_ad0), jnp.asarray(c_obs0))
        dp = (_sym_tangent(rng, cls_np), dc_ad, dc_obs)
        def fn(p):
            ops = condition.condition_hr_operators(p[0], cross_cov=p[1], obs_cov=p[2], f_cond_cap=0.90, lmin=2)
            return (ops.gain, ops.cond_cov, ops.projection, ops.residual_cov, ops.scale, ops.f_pre, ops.f_cond)
        return GradCase(fn, p0, dp, step=2e-5)

    if name == "condition.condition_hr[linear]":
        n_s, n_obs = 3, 2
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=1)
        gls0 = jnp.asarray(cls_np)
        w0 = jnp.asarray([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]], dtype=jnp.float64)
        ell = np.arange(lmax + 1, dtype=np.float64)
        n0 = jnp.asarray(np.where(ell >= 2, np.stack([2e-6 * (1.0 + 0.05 * ell), 3e-6 * (1.0 + 0.03 * ell)]), 0.0))
        obs_r0 = jnp.asarray(1e-3 * rng.standard_normal((n_obs, n_real)))
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        nz0 = jnp.asarray(rng.standard_normal((n_obs, n_real)))
        p0 = (gls0, w0, n0, obs_r0, z0, nz0)
        dp = (
            _sym_tangent(rng, cls_np, ncorr=1),
            _unit_dir(rng, w0.shape, 0.05),
            _prop_tangent(rng, n0, 0.05),
            _unit_dir(rng, obs_r0.shape, 1e-4),
            _unit_dir(rng, z0.shape, 0.2),
            _unit_dir(rng, nz0.shape, 0.2),
        )
        fn = lambda p: sht.complex_alm_to_real(
            condition.condition_hr(
                p[0], sht.real_to_complex_alm(p[3], lmax), p[4],
                obs_weights=p[1], noise_cov=p[2], noise_latents=p[5], lmin=2, lmax_cond=lmax - 2, ncorr=1,
            ),
            lmax,
        )
        return GradCase(fn, p0, dp, step=2e-5)

    if name == "condition.condition_hr[external]":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        obs_w = jnp.asarray([[0.5, 0.35, 0.15], [0.1, 0.3, 0.6]], dtype=jnp.float64)
        bw = np.array([0.2, 0.35, 0.45], dtype=np.float64)
        t0 = jnp.asarray(np.einsum("ks,srl,r->kl", np.asarray(obs_w), cls_np, bw))
        c_in0 = jnp.asarray(np.einsum("s,srl,r->l", bw, cls_np, bw) * 1.8)
        obs_r0 = jnp.asarray(1e-3 * rng.standard_normal(n_real))
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        nz0 = jnp.asarray(rng.standard_normal(n_real))
        dt = _prop_tangent(rng, t0, 0.05)
        dc = _prop_tangent(rng, c_in0, 0.05)
        p0 = (gls0, t0, c_in0, obs_r0, z0, nz0)
        dp = (_sym_tangent(rng, cls_np), dt, dc, _unit_dir(rng, (n_real,), 1e-4), _unit_dir(rng, z0.shape, 0.2), _unit_dir(rng, (n_real,), 0.2))
        def fn(p):
            c_ad, h_proj = condition.min_norm_cross_cov(p[0], obs_w, p[1], return_projection=True)
            a = condition.condition_hr(
                p[0], sht.real_to_complex_alm(p[3], lmax), p[4],
                cross_cov=c_ad, obs_cov=p[2], projection=h_proj, noise_latents=p[5], f_cond_cap=0.95, lmin=2,
            )
            return sht.complex_alm_to_real(a, lmax)
        return GradCase(fn, p0, dp, step=3e-5)

    if name == "condition.condition_hr_masked_resid":
        n_s = 3
        cls_np = _toy_shell_cls(n_s, lmax, ncorr=1)
        gls0 = jnp.asarray(cls_np)
        bw0 = jnp.asarray([0.2, 0.35, 0.45], dtype=jnp.float64)
        mask0 = jnp.asarray(np.clip(0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, npix)), 0.0, 1.0))
        obs_m0 = jnp.asarray(0.02 * rng.standard_normal(npix))
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        pn0 = jnp.asarray(rng.standard_normal(npix))
        sig0 = jnp.asarray(0.015)
        p0 = (gls0, obs_m0, mask0, z0, bw0, sig0, pn0)
        dp = (
            _sym_tangent(rng, cls_np, ncorr=1),
            _unit_dir(rng, (npix,), 0.01),
            _unit_dir(rng, (npix,), 0.05),
            _unit_dir(rng, z0.shape, 0.2),
            _unit_dir(rng, bw0.shape, 0.05),
            jnp.asarray(0.002),
            _unit_dir(rng, (npix,), 0.2),
        )
        fn = lambda p: sht.complex_alm_to_real(
            condition.condition_hr_masked_resid(
                p[0], p[1], p[2], p[3], obs_weights=p[4], sigma_pix=p[5], pix_noise_std=p[6], lmin=2, ncorr=1, niter=2
            ),
            lmax,
        )
        return GradCase(fn, p0, dp, step=3e-5)

    if name == "condition.forward_and_neg_log_posterior[lognormal]":
        n_s = 2
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        var0 = lognormal.cl2var(jnp.diagonal(gls0, axis1=0, axis2=1).T)
        bw0 = jnp.asarray([0.4, 0.6], dtype=jnp.float64)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        data0 = jnp.asarray(0.02 * rng.standard_normal(npix))
        iv0 = jnp.asarray(np.where(np.arange(npix) < npix // 2, 400.0, 0.0))
        pm0 = z0 + jnp.asarray(0.25 * rng.standard_normal((n_s, n_real)))
        pn0 = jnp.asarray(0.5 * rng.standard_normal(npix))
        p0 = (z0, data0, gls0, var0, bw0, pm0, pn0)
        dp = (
            _unit_dir(rng, z0.shape, 1.5),
            _unit_dir(rng, (npix,), 0.01),
            _sym_tangent(rng, cls_np),
            _unit_dir(rng, (n_s,), 1e-4),
            _unit_dir(rng, (n_s,), 0.05),
            _unit_dir(rng, pm0.shape, 1.5),
            _unit_dir(rng, (npix,), 1.0),
        )
        def fn(p):
            k_map = condition.forward_convergence_map(p[0], p[2], p[3], p[4], nside, lmax=lmax, model="lognormal")
            nlp = condition.masked_convergence_neg_log_posterior(
                p[0], p[1], iv0, p[2], p[3], p[4], nside, prior_mean=p[5], pix_noise_std=p[6], lmax=lmax, model="lognormal"
            )
            return (k_map, nlp)
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "condition.masked_convergence_neg_log_posterior[gaussian]":
        n_s = 2
        cls_np = _toy_shell_cls(n_s, lmax)
        gls0 = jnp.asarray(cls_np)
        var0 = lognormal.cl2var(jnp.diagonal(gls0, axis1=0, axis2=1).T)
        bw0 = jnp.asarray([0.4, 0.6], dtype=jnp.float64)
        z0 = jnp.asarray(rng.standard_normal((n_s, n_real)))
        data0 = jnp.asarray(0.02 * rng.standard_normal(npix))
        iv0 = jnp.asarray(np.where(np.arange(npix) < npix // 2, 400.0, 0.0))
        p0 = (z0, data0, gls0, bw0)
        dp = (_unit_dir(rng, z0.shape, 2.0), _unit_dir(rng, (npix,), 0.01), _sym_tangent(rng, cls_np), _unit_dir(rng, (n_s,), 0.05))
        fn = lambda p: condition.masked_convergence_neg_log_posterior(
            p[0], p[1], iv0, p[2], var0, p[3], nside, lmax=lmax, model="gaussian"
        )
        return GradCase(fn, p0, dp, step=1e-4)

    # -----------------------------------------------------------------------
    # 5. cmb primitives
    # -----------------------------------------------------------------------
    if name == "cmb.gaussian_alm_and_map":
        ell = np.arange(lmax + 1, dtype=np.float64)
        cl0 = jnp.asarray(np.where(ell >= 2, 1e-6 / (ell + 5.0) ** 2, 0.0))
        z0 = jnp.asarray(rng.standard_normal(n_real))
        dcl = _prop_tangent(rng, cl0, 0.05)
        dz = _unit_dir(rng, (n_real,), 0.5)
        fn = lambda p: (
            sht.complex_alm_to_real(cmb.gaussian_alm(p[0], latents=p[1], lmax=lmax), lmax),
            cmb.gaussian_map(p[0], nside, latents=p[1], lmax=lmax),
        )
        return GradCase(fn, (cl0, z0), (dcl, dz), step=1e-4)

    if name == "cmb.tail_power_spectrum":
        cls_np = _toy_shell_cls(3, lmax)
        w0 = jnp.asarray([0.2, 0.3, 0.5], dtype=jnp.float64)
        cl_sh = np.einsum("i,j,ijl->l", np.asarray(w0), np.asarray(w0), cls_np)
        # Strictly positive residual on ell >= 2 and strictly negative on ell < 2 (away from kink 0)
        cl_full0 = jnp.asarray(np.where(np.arange(lmax + 1) >= 2, 1.8 * cl_sh, -1e-6))
        dcl_full = _prop_tangent(rng, jnp.where(jnp.arange(lmax + 1) >= 2, cl_full0, 0.0), 0.05)
        p0 = (cl_full0, jnp.asarray(cls_np), w0)
        dp = (dcl_full, _sym_tangent(rng, cls_np), _unit_dir(rng, (3,), 0.05))
        fn = lambda p: cmb.tail_power_spectrum(p[0], p[1], p[2])
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "cmb.tail_power_spectrum[hybrid]":
        cls_np = _toy_shell_cls(4, lmax)
        w0 = jnp.asarray([0.15, 0.25, 0.3, 0.3], dtype=jnp.float64)
        cl_sh = np.einsum("i,j,ijl->l", np.asarray(w0), np.asarray(w0), cls_np)
        cl_full0 = jnp.asarray(np.where(np.arange(lmax + 1) >= 2, 1.8 * cl_sh, -1e-6))
        dcl_full = _prop_tangent(rng, jnp.where(np.arange(lmax + 1) >= 2, cl_full0, 0.0), 0.05)
        p0 = (cl_full0, jnp.asarray(cls_np), w0)
        dp = (dcl_full, _sym_tangent(rng, cls_np), _unit_dir(rng, (4,), 0.05))
        fn = lambda p: cmb.tail_power_spectrum(p[0], p[1], p[2], ncorr=1, ncorr_full_below_ell=6)
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "cmb.observe_cmb[shared_mask]":
        ell = np.arange(lmax + 1, dtype=np.float64)
        k0 = jnp.asarray(0.02 * rng.standard_normal(npix))
        resp0 = jnp.asarray(np.where(ell >= 2, 0.98 - 0.005 * ell, 0.0))
        filt0 = jnp.asarray(np.where((ell >= 2) & (ell <= lmax - 2), 1.0, 0.0))
        mask0 = jnp.asarray(np.clip(0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, npix)), 0.0, 1.0))
        ncl0 = jnp.asarray(np.where(ell >= 2, 5e-8 * (1.0 + (ell / 10.0) ** 2), 0.0))
        nz0 = jnp.asarray(rng.standard_normal(n_real))
        p0 = (k0, resp0, filt0, mask0, ncl0, nz0)
        dp = (
            _unit_dir(rng, (npix,), 0.01),
            _unit_dir(rng, (lmax + 1,), 0.05).at[:2].set(0.0),
            _unit_dir(rng, (lmax + 1,), 0.05),
            _unit_dir(rng, (npix,), 0.05),
            _prop_tangent(rng, ncl0, 0.05),
            _unit_dir(rng, (n_real,), 0.5),
        )
        fn = lambda p: cmb.observe_cmb(
            p[0], lmax=lmax, response_ell=p[1], filter_ell=p[2], mask=p[3], noise_cl=p[4], noise_latents=p[5], niter=2
        )
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "cmb.observe_cmb[alm_separate_noise_mask]":
        ell = np.arange(lmax + 1, dtype=np.float64)
        a_r0 = jnp.asarray(0.02 * rng.standard_normal(n_real))
        resp0 = jnp.asarray(np.where(ell >= 2, 0.98 - 0.005 * ell, 0.0))
        filt0 = jnp.asarray(np.where((ell >= 2) & (ell <= lmax - 2), 1.0, 0.0))
        mask0 = jnp.asarray(np.clip(0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, npix)), 0.0, 1.0))
        nmask0 = mask0**0.8
        ncl0 = jnp.asarray(np.where(ell >= 2, 5e-8 * (1.0 + (ell / 10.0) ** 2), 0.0))
        nz0 = jnp.asarray(rng.standard_normal(n_real))
        p0 = (a_r0, resp0, mask0, nmask0, ncl0, nz0)
        dp = (
            _unit_dir(rng, (n_real,), 0.01),
            _unit_dir(rng, (lmax + 1,), 0.05).at[:2].set(0.0),
            _unit_dir(rng, (npix,), 0.05),
            _unit_dir(rng, (npix,), 0.05),
            _prop_tangent(rng, ncl0, 0.05),
            _unit_dir(rng, (n_real,), 0.5),
        )
        fn = lambda p: cmb.observe_cmb(
            sht.real_to_complex_alm(p[0], lmax), nside=nside, lmax=lmax,
            response_ell=p[1], filter_ell=filt0, mask=p[2], noise_mask=p[3],
            noise_cl=p[4], noise_latents=p[5], input_is_alm=True,
        )
        return GradCase(fn, p0, dp, step=1e-4)

    # -----------------------------------------------------------------------
    # 6. catalog primitives
    # -----------------------------------------------------------------------
    if name == "catalog.rotate_and_compose_ellipticity":
        n_pts = 64
        em0 = jnp.asarray(rng.uniform(0.05, 0.45, n_pts))
        ang0 = jnp.asarray(rng.uniform(0.0, 2.0 * math.pi, n_pts))
        g1_0 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
        g2_0 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
        p0 = (em0, ang0, g1_0, g2_0)
        dp = (_unit_dir(rng, (n_pts,), 0.05), _unit_dir(rng, (n_pts,), 0.1), _unit_dir(rng, (n_pts,), 0.02), _unit_dir(rng, (n_pts,), 0.02))
        def fn(p):
            e1n, e2n = catalog.rotate_ellipticity(p[0], rotation_angle=p[1])
            ss1, ss2 = catalog.compose_ellipticity(e1n, e2n, p[2], p[3], composition="seitz_schneider")
            ln1, ln2 = catalog.compose_ellipticity(e1n, e2n, p[2], p[3], composition="linear")
            return (ss1, ss2, ln1, ln2)
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "catalog.paint_sources[seitz_schneider,IAU]":
        n_pts, nbins = 80, 2
        ra = jnp.asarray(rng.uniform(0.0, 360.0, n_pts))
        dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_pts))))
        tomo = rng.integers(0, nbins, size=n_pts)
        k_r0 = jnp.asarray(0.02 * rng.standard_normal((nbins, n_real)))
        em0 = jnp.asarray(rng.uniform(0.05, 0.4, n_pts))
        ang0 = jnp.asarray(rng.uniform(0.0, 2.0 * math.pi, n_pts))
        p0 = (k_r0, em0, ang0)
        dp = (_unit_dir(rng, (nbins, n_real), 0.01), _unit_dir(rng, (n_pts,), 0.05), _unit_dir(rng, (n_pts,), 0.1))
        def fn(p):
            cat = catalog.paint_sources(
                ra, dec, p[1], kappa_alm=sht.real_to_complex_alm(p[0], lmax), tomo_bin=tomo,
                rotation_angle=p[2], reduced_shear=True, composition="seitz_schneider",
                spin2="IAU", lmax=lmax, epsilon=1e-12,
            )
            return (cat.e1, cat.e2, cat.g1_true, cat.g2_true, cat.kappa_true)
        return GradCase(fn, p0, dp, step=5e-4)

    if name == "catalog.paint_sources[linear,HEALPix,shear_alm]":
        n_pts = 80
        ra = jnp.asarray(rng.uniform(0.0, 360.0, n_pts))
        dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_pts))))
        sh_r0 = _zero_spin2_low_ell(jnp.asarray(0.02 * rng.standard_normal((2, n_real))), lmax)
        em0 = jnp.asarray(rng.uniform(0.05, 0.4, n_pts))
        key = jax.random.PRNGKey(42)
        p0 = (sh_r0, em0)
        dp = (_zero_spin2_low_ell(_unit_dir(rng, (2, n_real), 0.01), lmax), _unit_dir(rng, (n_pts,), 0.05))
        def fn(p):
            cat = catalog.paint_sources(
                ra, dec, p[1], shear_alm=sht.real_to_complex_alm(p[0], lmax),
                key=key, reduced_shear=False, composition="linear",
                spin2="HEALPix", lmax=lmax, epsilon=1e-12,
            )
            return (cat.e1, cat.e2, cat.g1_true, cat.g2_true)
        return GradCase(fn, p0, dp, step=1e-2)

    if name == "catalog.inject_systematics":
        n_pts, nbins = 120, 3
        tomo = jnp.asarray(rng.integers(0, nbins, size=n_pts, dtype=np.int32))
        e1_0 = jnp.asarray(rng.normal(0.0, 0.25, n_pts))
        e2_0 = jnp.asarray(rng.normal(0.0, 0.25, n_pts))
        p1_0 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
        p2_0 = jnp.asarray(rng.normal(0.0, 0.04, n_pts))
        de1_0 = jnp.asarray(rng.normal(0.0, 0.01, n_pts))
        de2_0 = jnp.asarray(rng.normal(0.0, 0.01, n_pts))
        q1_0 = jnp.asarray(rng.normal(0.0, 0.005, n_pts))
        q2_0 = jnp.asarray(rng.normal(0.0, 0.005, n_pts))
        alpha0 = jnp.asarray(rng.uniform(-0.05, 0.05, nbins))
        beta0 = jnp.asarray(rng.uniform(-1.0, 1.0, nbins))
        eta0 = jnp.asarray(rng.uniform(-1.5, 1.5, nbins))
        c1_0 = jnp.asarray(rng.uniform(-1e-3, 1e-3, nbins))
        c2_0 = jnp.asarray(rng.uniform(-1e-3, 1e-3, nbins))
        p0 = (e1_0, e2_0, p1_0, p2_0, de1_0, de2_0, q1_0, q2_0, alpha0, beta0, eta0, c1_0, c2_0)
        dp = tuple(_unit_dir(rng, x.shape, 0.05) for x in p0)
        fn = lambda p: catalog.inject_systematics(
            p[0], p[1], psf=(p[2], p[3]), alpha=p[8],
            psf_residual=(p[4], p[5]), beta=p[9],
            psf_size_residual=(p[6], p[7]), eta=p[10],
            additive=(p[11], p[12]), tomo_bin=tomo,
        )
        return GradCase(fn, p0, dp, step=1e-4)

    # -----------------------------------------------------------------------
    # 7. theory primitives (analytic JAX background, growth, P(k,z), shell_cls, cloelib)
    # -----------------------------------------------------------------------
    if name == "theory.background_and_growth":
        z0 = jnp.asarray([0.1, 0.5, 1.2, 2.5])
        p0 = (jnp.asarray(0.3153), jnp.asarray(0.0493), jnp.asarray(0.6736), jnp.asarray(-0.95), jnp.asarray(0.06), z0)
        dp = (jnp.asarray(0.02), jnp.asarray(0.005), jnp.asarray(0.02), jnp.asarray(0.05), jnp.asarray(0.01), _unit_dir(rng, (4,), 0.05))
        def fn(p):
            c = theory.Cosmology(omega_m=p[0], omega_b=p[1], h=p[2], w0=p[3], m_nu=p[4])
            return (
                theory.hubble_e(c, p[5]),
                theory.comoving_distance(c, p[5]),
                theory.linear_growth(c, p[5]),
            )
        return GradCase(fn, p0, dp, step=2e-4)

    if name == "theory.linear_matter_power[total,As]":
        k0 = jnp.geomspace(1e-3, 5.0, 24)
        z0 = jnp.asarray([0.0, 0.5, 1.5])
        p0 = (jnp.asarray(0.3153), jnp.asarray(0.0493), jnp.asarray(0.6736), jnp.asarray(0.9649), jnp.asarray(2.1e-9), jnp.asarray(-0.95), jnp.asarray(0.06))
        dp = (jnp.asarray(0.02), jnp.asarray(0.004), jnp.asarray(0.02), jnp.asarray(0.02), jnp.asarray(1e-10), jnp.asarray(0.05), jnp.asarray(0.01))
        def fn(p):
            c = theory.Cosmology(omega_m=p[0], omega_b=p[1], h=p[2], n_s=p[3], A_s=p[4], w0=p[5], m_nu=p[6])
            return jnp.log(theory.linear_matter_power(c, k0, z0, matter_type="total"))
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "theory.nonlinear_matter_power[total,sigma8]":
        k0 = jnp.geomspace(1e-2, 5.0, 24)
        z0 = jnp.asarray([0.0, 0.5, 1.5])
        p0 = (jnp.asarray(0.3153), jnp.asarray(0.0493), jnp.asarray(0.6736), jnp.asarray(0.9649), jnp.asarray(0.811), jnp.asarray(-0.95), jnp.asarray(0.06))
        dp = (jnp.asarray(0.02), jnp.asarray(-0.004), jnp.asarray(-0.02), jnp.asarray(0.02), jnp.asarray(0.03), jnp.asarray(0.05), jnp.asarray(-0.01))
        c_ref = theory.Cosmology(omega_m=p0[0], omega_b=p0[1], h=p0[2], n_s=p0[3], sigma_8=p0[4], A_s=None, w0=p0[5], m_nu=p0[6])
        # Constant normalization avoids the log(1e4) ~ 9.2 additive roundoff floor in FD while testing every (z, k) mode equally
        p_ref_tot = jax.lax.stop_gradient(theory.nonlinear_matter_power(c_ref, k0, z0, matter_type="total"))
        p_ref_cb = jax.lax.stop_gradient(theory.nonlinear_matter_power(c_ref, k0, z0, matter_type="cb"))
        def fn(p):
            c = theory.Cosmology(omega_m=p[0], omega_b=p[1], h=p[2], n_s=p[3], sigma_8=p[4], A_s=None, w0=p[5], m_nu=p[6])
            return (
                theory.nonlinear_matter_power(c, k0, z0, matter_type="total") / p_ref_tot,
                theory.nonlinear_matter_power(c, k0, z0, matter_type="cb") / p_ref_cb,
            )
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "theory.PowerSpectrumCorrection":
        zg = jnp.linspace(0.0, 2.0, 9)
        ln_kg = jnp.linspace(math.log(1e-3), math.log(10.0), 17)
        lr0 = jnp.asarray(0.05 * rng.standard_normal((9, 17)))
        # Interior query points strictly away from bilinear grid knots
        z_q = jnp.asarray([0.13, 0.62, 1.37])
        k_q = jnp.asarray([0.0045, 0.083, 0.71, 3.8])
        p0 = (lr0, k_q, z_q)
        dp = (_unit_dir(rng, lr0.shape, 0.05), _prop_tangent(rng, k_q, 0.02), _unit_dir(rng, z_q.shape, 0.02))
        def fn(p):
            corr = theory.PowerSpectrumCorrection(z_grid=zg, ln_k_grid=ln_kg, log_ratio=p[0])
            return corr.eval_ratio(p[1], p[2])
        return GradCase(fn, p0, dp, step=2e-4)

    if name == "theory.shell_cls[limber]":
        c_ref = theory.Cosmology(sigma_8=0.811, A_s=None)
        shells = theory.linear_windows(theory.distance_grid(c_ref, 0.0, 1.0, num=4))
        b0 = jnp.asarray([1.1, 1.3, 1.5], dtype=jnp.float64)
        p0 = (jnp.asarray(0.3153), jnp.asarray(0.811), jnp.asarray(0.6736), jnp.asarray(0.9649), jnp.asarray(-0.95), b0)
        dp = (jnp.asarray(0.015), jnp.asarray(0.02), jnp.asarray(0.015), jnp.asarray(0.015), jnp.asarray(0.04), _unit_dir(rng, (3,), 0.05))
        def fn(p):
            c = theory.Cosmology(omega_m=p[0], omega_b=0.0493, h=p[2], n_s=p[3], sigma_8=p[1], A_s=None, w0=p[4], m_nu=0.06)
            return theory.shell_cls(c, shells, lmax=30, bias=p[5], method="limber")
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "theory.shell_cls[hybrid]":
        c_ref = theory.Cosmology(sigma_8=0.811, A_s=None)
        shells = theory.linear_windows(theory.distance_grid(c_ref, 0.0, 1.0, num=4))
        b0 = jnp.asarray([1.1, 1.3, 1.5], dtype=jnp.float64)
        p0 = (jnp.asarray(0.3153), jnp.asarray(0.811), jnp.asarray(0.6736), jnp.asarray(0.9649), jnp.asarray(-0.95), b0)
        dp = (jnp.asarray(0.015), jnp.asarray(0.02), jnp.asarray(0.015), jnp.asarray(0.015), jnp.asarray(0.04), _unit_dir(rng, (3,), 0.05))
        def fn(p):
            c = theory.Cosmology(omega_m=p[0], omega_b=0.0493, h=p[2], n_s=p[3], sigma_8=p[1], A_s=None, w0=p[4], m_nu=0.06)
            return theory.shell_cls(c, shells, lmax=40, bias=p[5], method="hybrid", ell_limber=20, n_k=512)
        return GradCase(fn, p0, dp, step=1e-4)

    if name == "theory.cloelib_shell_cls":
        pytest.importorskip("cloelib")
        c_ref = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-0.95, m_nu=0.06, log10_T_AGN=7.8)
        shells = theory.linear_windows(theory.distance_grid(c_ref, 0.0, 0.9, num=4))
        pk_fb = theory.make_cloelib_pk(z_max=1.1, nonlinear_model="mead2020_feedback", matter_type="total", n_z=16)
        p0 = (
            jnp.asarray(0.3153), jnp.asarray(0.0493), jnp.asarray(0.6736),
            jnp.asarray(0.9649), jnp.asarray(2.1e-9), jnp.asarray(-0.95),
            jnp.asarray(0.06), jnp.asarray(7.8), jnp.asarray(1.25),
        )
        dp = (
            jnp.asarray(0.01), jnp.asarray(0.002), jnp.asarray(0.01),
            jnp.asarray(0.01), jnp.asarray(1e-10), jnp.asarray(0.02),
            jnp.asarray(0.005), jnp.asarray(0.05), jnp.asarray(0.05),
        )
        def fn(p):
            c = theory.Cosmology(
                omega_m=p[0], omega_b=p[1], h=p[2], n_s=p[3], A_s=p[4], w0=p[5], m_nu=p[6], log10_T_AGN=p[7]
            )
            return theory.shell_cls_from_pk(c, shells, lmax=30, pk_fn=pk_fb, bias=p[8], method="hybrid", ell_limber=16, n_k=512)
        return GradCase(fn, p0, dp, step=3e-4)

    # -----------------------------------------------------------------------
    # 8. transfer.apply (expected-weight mode, all layers)
    # -----------------------------------------------------------------------
    if name == "transfer.apply[expected]":
        n_pts = 40
        names = ("a", "b", "c")
        k = jax.random.split(jax.random.PRNGKey(12), 4)
        def layer(key, n_out):
            return transfer._init_mlp(key, (3, 16, 16, n_out))
        d0, d1 = jnp.zeros(3), jnp.ones(3)
        model = transfer.TransferModel(
            detection=transfer.Detection(params=layer(k[0], 1), mean=d0, scale=d1,
                                         calibration=jnp.array([1.0, 0.2]), input_names=names),
            measurement=transfer.Measurement(params=layer(k[1], 3 * (1 + 2 + 3)), mean=d0, scale=d1,
                                             out_mean=jnp.zeros(2), out_scale=jnp.ones(2),
                                             out_min=jnp.full(2, -1e3), out_max=jnp.full(2, 1e3),
                                             n_components=3, input_names=names, output_names=("y1", "y2")),
            shapes=transfer.Shapes(params=layer(k[2], 3), mean=d0, scale=d1, additive=jnp.array([1e-3, -2e-3]),
                                   input_names=names),
            response=transfer.ShearResponse(params=layer(k[3], 1), mean=d0, scale=d1, selection=jnp.asarray(0.03),
                                            input_names=names),
        )
        p0 = tuple(jnp.asarray(rng.normal(0.0, 1.0, n_pts)) for _ in names) + tuple(
            jnp.asarray(rng.normal(0.0, s, (n_pts, 2))) for s in (0.25, 0.03, 0.03))
        dp = tuple(_scale_tangent(rng, x, 0.05) for x in p0)
        latents = transfer.draw_latents(jax.random.PRNGKey(13), model, n_pts, dtype=jnp.float64)
        def fn(p):
            out = transfer.apply(model, dict(zip(names, p[:3])), latents, selection="expected",
                                 e_int=p[3], e_psf=p[4], gamma=p[5])
            return (out["p_det"], out["y1"], out["y2"], out["e"])
        return GradCase(fn, p0, dp, step=1e-4)

    # -----------------------------------------------------------------------
    # 9. images.rendering (JAX-GalSim backend)
    # -----------------------------------------------------------------------
    if name.startswith("pixel.render_"):
        pytest.importorskip("jax_galsim")
        from narcissus.images import GalaxyParams, PsfSpec, render_batch, render_stamp

        if name == "pixel.render_stamp[exponential,gaussian]":
            p0 = (
                jnp.asarray(120.0), jnp.asarray(0.45), jnp.asarray(0.03),
                jnp.asarray(-0.02), jnp.asarray(1.03), jnp.asarray(0.15),
                jnp.asarray(-0.2), jnp.asarray(0.65), jnp.asarray(0.01), jnp.asarray(-0.015),
            )
            dp = (
                jnp.asarray(5.0), jnp.asarray(0.02), jnp.asarray(0.01),
                jnp.asarray(0.01), jnp.asarray(0.01), jnp.asarray(0.05),
                jnp.asarray(0.05), jnp.asarray(0.02), jnp.asarray(0.01), jnp.asarray(0.01),
            )

            def fn(p):
                gal = GalaxyParams(
                    profile="exponential", flux=p[0], hlr=p[1], g1=p[2], g2=p[3],
                    mu=p[4], dx=p[5], dy=p[6],
                )
                psf = PsfSpec(kind="gaussian", fwhm=p[7], g1=p[8], g2=p[9])
                return render_stamp(gal, psf, nx=32, ny=32, scale=0.187, backend="jax", fft_size=128)

            return GradCase(fn, p0, dp, step=1e-4)

        if name == "pixel.render_batch[exponential,interpolated]":
            n = 4
            yy, xx = np.mgrid[-16:16, -16:16] * 0.06
            psf_img = np.exp(-0.5 * (xx**2 + yy**2) / 0.25**2)
            psf_img /= psf_img.sum()
            psf = PsfSpec(kind="interpolated", image=psf_img, scale=0.06, x_interpolant="lanczos3")
            p0 = (
                jnp.asarray(rng.uniform(50.0, 200.0, n)),
                jnp.asarray(rng.uniform(0.35, 0.7, n)),
                jnp.asarray(rng.uniform(-0.05, 0.05, n)),
                jnp.asarray(rng.uniform(-0.05, 0.05, n)),
                jnp.asarray(rng.uniform(0.97, 1.05, n)),
                jnp.asarray(rng.uniform(-0.3, 0.3, n)),
                jnp.asarray(rng.uniform(-0.3, 0.3, n)),
            )
            dp = tuple(_scale_tangent(rng, x, 0.05) for x in p0)

            def fn(p):
                cols = dict(flux=p[0], hlr=p[1], g1=p[2], g2=p[3], mu=p[4], dx=p[5], dy=p[6])
                return render_batch(
                    "exponential", cols, psf, nx=32, ny=32, scale=0.187,
                    backend="jax", fft_size=128,
                )

            return GradCase(fn, p0, dp, step=1e-4)

        if name == "pixel.render_batch[bdf_spergel,interpolated]":
            n = 4
            yy, xx = np.mgrid[-16:16, -16:16] * 0.06
            psf_img = np.exp(-0.5 * (xx**2 + yy**2) / 0.25**2)
            psf_img /= psf_img.sum()
            psf = PsfSpec(kind="interpolated", image=psf_img, scale=0.06, x_interpolant="lanczos3")
            p0 = (
                jnp.asarray(rng.uniform(50.0, 200.0, n)),
                jnp.asarray(rng.uniform(0.35, 0.7, n)),
                jnp.asarray(rng.uniform(-0.05, 0.05, n)),
                jnp.asarray(rng.uniform(-0.05, 0.05, n)),
                jnp.asarray(rng.uniform(0.97, 1.05, n)),
                jnp.asarray(rng.uniform(-0.3, 0.3, n)),
                jnp.asarray(rng.uniform(-0.3, 0.3, n)),
                jnp.asarray(rng.uniform(0.2, 0.6, n)),
                jnp.asarray(rng.uniform(0.2, 0.4, n)),
            )
            dp = tuple(_scale_tangent(rng, x, 0.05) for x in p0)

            def fn(p):
                cols = dict(
                    flux=p[0], hlr=p[1], g1=p[2], g2=p[3], mu=p[4],
                    dx=p[5], dy=p[6], bulge_frac=p[7], bulge_hlr=p[8],
                )
                return render_batch(
                    "bdf_spergel", cols, psf, nx=32, ny=32, scale=0.187,
                    backend="jax", fft_size=128,
                )

            return GradCase(fn, p0, dp, step=1e-4)

    raise KeyError(f"Unknown gradient gate case: {name}")


ALL_PRIMITIVES = [
    # sht (HEALPix, ring subsets, GL, off-grid points, harmonic filters)
    "sht.alm2map[spin=0]",
    "sht.alm2map[spin=2]",
    "sht.adjoint_alm2map[spin=0]",
    "sht.adjoint_alm2map[spin=2]",
    "sht.map2alm[spin=0,uniform]",
    "sht.map2alm[spin=2,weighted]",
    "sht.adjoint_map2alm[spin=0]",
    "sht.adjoint_map2alm[spin=2]",
    "sht.alm2map_rings[spin=0]",
    "sht.alm2map_rings[spin=2]",
    "sht.adjoint_alm2map_rings[spin=2]",
    "sht.alm2map_gl[spin=0]",
    "sht.alm2map_gl[spin=2]",
    "sht.adjoint_alm2map_gl[spin=0]",
    "sht.adjoint_alm2map_gl[spin=2]",
    "sht.map2alm_gl[spin=0]",
    "sht.map2alm_gl[spin=2]",
    "sht.adjoint_map2alm_gl[spin=0]",
    "sht.adjoint_map2alm_gl[spin=2]",
    "sht.synthesis_points[spin=0]",
    "sht.synthesis_points[spin=2]",
    "sht.adjoint_synthesis_points[spin=2]",
    "sht.almxfl",
    "sht.cosine_taper",
    "sht.alm2cl",
    # lognormal
    "lognormal.cl2corr_corr2cl_cl2var",
    "lognormal.gaussian_to_lognormal_spectrum",
    "lognormal.solve_gaussian_spectrum",
    "lognormal.solve_gaussian_spectra",
    "lognormal.solve_gaussian_spectra[hybrid]",
    "lognormal.ensure_positive_definite",
    "lognormal.iternorm_weights",
    "lognormal.correlate_latents[cholesky]",
    "lognormal.correlate_latents[iternorm]",
    "lognormal.correlate_latents[hybrid]",
    "lognormal.gaussian_alms_to_lognormal_shells[healpix]",
    "lognormal.gaussian_alms_to_lognormal_shells[GL]",
    "lognormal.lognormal_shells[healpix]",
    "lognormal.lognormal_shells[GL]",
    "lognormal.lognormal_shells[gen_lmax,healpix]",
    "lognormal.lognormal_shells[gen_lmax,GL]",
    # lensing
    "lensing.shell_lensing_weight",
    "lensing.flat_lcdm_background",
    "lensing.born_recurrence_coeffs",
    "lensing.born_convergence",
    "lensing.born_weights_matrix_and_source_cmb",
    "lensing.shell_cells",
    "lensing.born_quadrature_weights",
    "lensing.born_weights[point]",
    "lensing.born_source_weights[chi_sources]",
    "lensing.born_cmb_convergence[healpix]",
    "lensing.born_cmb_convergence[GL]",
    "lensing.born_lensing[healpix]",
    "lensing.born_lensing[GL,return_shells=False]",
    "lensing.stream_born_convergence[healpix]",
    "lensing.stream_born_convergence[GL]",
    "lensing.stream_born_convergence[gen_lmax,healpix]",
    "lensing.stream_born_lensing[healpix]",
    "lensing.stream_born_lensing[GL]",
    "lensing.stream_born_lensing[gen_lmax,GL,power_matched_tail]",
    "lensing.stream_born_convergence_from_key[GL,hybrid]",
    "lensing.stream_born_lensing_from_key[healpix,banded]",
    "lensing.stream_born_lensing_from_key[gen_lmax,GL,hybrid,power_matched_tail]",
    "lensing.kappa_alm_to_shear_alm",
    "lensing.kappa_to_shear[healpix]",
    "lensing.kappa_to_shear[GL]",
    # condition
    "condition.min_norm_cross_cov[solve]",
    "condition.min_norm_cross_cov[pinv]",
    "condition.min_norm_cross_cov[pinv,rank_deficient]",
    "condition.condition_hr_operators[linear]",
    "condition.condition_hr_operators[external,cap]",
    "condition.condition_hr[linear]",
    "condition.condition_hr[external]",
    "condition.condition_hr_masked_resid",
    "condition.forward_and_neg_log_posterior[lognormal]",
    "condition.masked_convergence_neg_log_posterior[gaussian]",
    # cmb
    "cmb.gaussian_alm_and_map",
    "cmb.tail_power_spectrum",
    "cmb.tail_power_spectrum[hybrid]",
    "cmb.observe_cmb[shared_mask]",
    "cmb.observe_cmb[alm_separate_noise_mask]",
    # catalog
    "catalog.rotate_and_compose_ellipticity",
    "catalog.paint_sources[seitz_schneider,IAU]",
    "catalog.paint_sources[linear,HEALPix,shear_alm]",
    "catalog.inject_systematics",
    # theory
    "theory.background_and_growth",
    "theory.linear_matter_power[total,As]",
    "theory.nonlinear_matter_power[total,sigma8]",
    "theory.PowerSpectrumCorrection",
    "theory.shell_cls[limber]",
    "theory.shell_cls[hybrid]",
    "theory.cloelib_shell_cls",
    # transfer
    "transfer.apply[expected]",
    # pixel (JAX-GalSim renderer)
    "pixel.render_stamp[exponential,gaussian]",
    "pixel.render_batch[exponential,interpolated]",
    "pixel.render_batch[bdf_spergel,interpolated]",
]


def _normalized_cotangents(rng: np.random.Generator, jvp_y: Any) -> tuple[Any, Any]:
    """Build (pure_random_cotangent, well_conditioned_fd_cotangent) normalized per output leaf.

    Per-leaf normalization by `1 / ||jvp_leaf||` ensures every output of a multi-output
    primitive contributes equally. `cot_rand` is independent of `jvp_y` for the exact
    JVP/VJP transpose check; `cot_fd` blends `cot_rand` with `unit(jvp_y)` so the scalar
    VJP-vs-FD projection cannot suffer accidental ~1000x random sign cancellation.
    """
    leaves, treedef = jax.tree_util.tree_flatten(jvp_y)
    rand_leaves = []
    fd_leaves = []
    for leaf in leaves:
        arr = np.asarray(leaf, dtype=np.float64)
        jnorm = float(np.linalg.norm(arr))
        scale = 1.0 / max(jnorm, 1e-12)
        r = rng.standard_normal(arr.shape)
        rnorm = float(np.linalg.norm(r))
        r_unit = r / rnorm if rnorm > 0.0 else r
        rand_leaves.append(jnp.asarray(r_unit * scale, dtype=jnp.float64))
        if jnorm > 0.0:
            j_unit = arr / jnorm
            blend = 0.5 * j_unit + 0.5 * r_unit
        else:
            blend = r_unit
        fd_leaves.append(jnp.asarray(blend * scale, dtype=jnp.float64))
    return treedef.unflatten(rand_leaves), treedef.unflatten(fd_leaves)


def _max_leaf_rel_l2(fd_y: Any, jvp_y: Any) -> float:
    """Worst-case per-leaf relative L2 discrepancy between FD and JVP across all output leaves."""
    worst = 0.0
    for f_leaf, j_leaf in zip(jax.tree_util.tree_leaves(fd_y), jax.tree_util.tree_leaves(jvp_y), strict=True):
        diff = float(jnp.linalg.norm(f_leaf - j_leaf))
        ref = float(jnp.linalg.norm(j_leaf))
        if ref == 0.0:
            worst = max(worst, diff)
        else:
            worst = max(worst, diff / ref)
    return worst


@pytest.mark.parametrize("name", ALL_PRIMITIVES)
def test_primitive_jvp_vjp_and_fd(name: str):
    """Verify float64 JVP/VJP transpose (<1e-12) and central FD (<1e-10) on every differentiable primitive."""
    case = _build_case(name)
    fn_jit = jax.jit(case.fn)

    y0, jvp_y = jax.jvp(fn_jit, (case.primals,), (case.tangents,))
    _tree_assert_finite(y0, f"{name}:y0")
    _tree_assert_finite(jvp_y, f"{name}:jvp")

    rng_cot = np.random.default_rng(_case_seed(name, salt=997))
    cot_rand, cot_fd = _normalized_cotangents(rng_cot, jvp_y)
    _, vjp_fn = jax.vjp(fn_jit, case.primals)
    (vjp_x_rand,) = vjp_fn(cot_rand)
    (vjp_x_fd,) = vjp_fn(cot_fd)
    _tree_assert_finite(vjp_x_rand, f"{name}:vjp_rand")
    _tree_assert_finite(vjp_x_fd, f"{name}:vjp_fd")

    jvp_dot = _tree_dot(jvp_y, cot_rand)
    vjp_dot = _tree_dot(case.tangents, vjp_x_rand)

    h = case.step
    x_plus = jax.tree_util.tree_map(lambda x, dx: x + h * dx, case.primals, case.tangents)
    x_minus = jax.tree_util.tree_map(lambda x, dx: x - h * dx, case.primals, case.tangents)
    y_plus = fn_jit(x_plus)
    y_minus = fn_jit(x_minus)
    fd_y = jax.tree_util.tree_map(lambda yp, ym: (yp - ym) / (2.0 * h), y_plus, y_minus)

    vjp_fd_dot = _tree_dot(case.tangents, vjp_x_fd)
    fd_dot = _tree_dot(fd_y, cot_fd)
    rel_l2 = _max_leaf_rel_l2(fd_y, jvp_y)

    denom_tv = max(abs(jvp_dot), abs(vjp_dot), 1e-30)
    denom_fd = max(abs(vjp_fd_dot), abs(fd_dot), 1e-30)
    rel_tv = abs(jvp_dot - vjp_dot) / denom_tv
    rel_fd = abs(vjp_fd_dot - fd_dot) / denom_fd
    print(
        f"\n[GRAD] {name:52s} | JVP-VJP={rel_tv:.2e} | VJP-FD={rel_fd:.2e} | L2-FD={rel_l2:.2e} | step={h:.0e}"
    )

    np.testing.assert_allclose(
        jvp_dot, vjp_dot, rtol=case.rtol_transpose, atol=case.atol_transpose,
        err_msg=f"{name}: JVP/VJP transpose mismatch (jvp={jvp_dot}, vjp={vjp_dot}, rel={rel_tv:.3e})",
    )
    np.testing.assert_allclose(
        vjp_fd_dot, fd_dot, rtol=case.rtol_fd, atol=case.atol_fd,
        err_msg=f"{name}: VJP/FD mismatch (vjp={vjp_fd_dot}, fd={fd_dot}, rel={rel_fd:.3e}, step={h:.0e})",
    )
    assert rel_l2 < case.rtol_l2, (
        f"{name}: per-leaf L2 FD vs JVP mismatch (max_leaf_rel_l2={rel_l2:.3e}, step={h:.0e})"
    )


def test_kaiser_squires_sign_convention():
    """Verify curved-sky Kaiser-Squires uses HEALPix/GLASS/KaRMMa minus sign (opposite to jax-fli)."""
    lmax = 32
    fl = np.asarray(lensing.kappa_to_shear_factor(lmax, dtype=jnp.float64))
    assert fl[0] == 0.0 and fl[1] == 0.0
    ell = np.arange(2, lmax + 1, dtype=np.float64)
    expected = -np.sqrt((ell + 2.0) * (ell - 1.0) / (ell * (ell + 1.0)))
    np.testing.assert_allclose(fl[2:], expected, rtol=1e-15, atol=1e-16)
    assert np.all(fl[2:] < 0.0)

    # Pure E-mode output (B_lm == 0) with exact negative sign on kappa_alm
    ones = jnp.ones(sht.nalm(lmax), dtype=jnp.complex128)
    eb = np.asarray(lensing.kappa_alm_to_shear_alm(ones, lmax=lmax))
    assert eb.shape == (2, sht.nalm(lmax))
    np.testing.assert_array_equal(eb[1], 0.0)
    np.testing.assert_allclose(eb[0, : lmax + 1].real, fl, rtol=1e-15, atol=1e-16)
