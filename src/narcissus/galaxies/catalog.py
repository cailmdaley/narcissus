"""Off-grid weak-lensing shear painting onto real galaxy catalogues.

Evaluates convergence and shear spherical harmonic coefficients at exact galaxy
`(ra, dec)` positions via `sht.synthesis_points` (zero HEALPix pixel window),
applies an explicit typed spin-2 sign convention (`"IAU"` or `"HEALPix"`),
rotates intrinsic ellipticity moduli using an explicit JAX PRNG key, and
composes intrinsic shapes with reduced shear or shear via Seitz-Schneider or
linear addition.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Literal

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Int
import numpy as np

from ..fields import _gpu_sht, lensing, sht

Spin2Convention = Literal["IAU", "HEALPix"]
Composition = Literal["seitz_schneider", "linear"]


def _spin2_sign(spin2: Spin2Convention) -> float:
    if not isinstance(spin2, str) or spin2 not in ("IAU", "HEALPix"):
        raise ValueError(
            f"spin2 must be 'IAU' or 'HEALPix', got {spin2!r} ({type(spin2).__name__})"
        )
    return -1.0 if spin2 == "IAU" else 1.0


def _check_composition(composition: Composition) -> None:
    if not isinstance(composition, str) or composition not in ("seitz_schneider", "linear"):
        raise ValueError(
            f"composition must be 'seitz_schneider' or 'linear', got {composition!r}"
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PaintedCatalog:
    """Observed shear catalogue painted from spherical harmonic fields.

    All ellipticity and shear components `(e1, e2, e1_noise, e2_noise, g1_true,
    g2_true)` are expressed in the declared `spin2` convention (`"IAU"` flips
    the second component relative to `"HEALPix"`).
    """

    ra: ArrayLike
    dec: ArrayLike
    e1: ArrayLike
    e2: ArrayLike
    weight: ArrayLike
    e1_noise: ArrayLike
    e2_noise: ArrayLike
    g1_true: ArrayLike
    g2_true: ArrayLike
    kappa_true: ArrayLike | None
    tomo_bin: ArrayLike | None
    spin2: Spin2Convention
    composition: Composition
    reduced_shear: bool

    def tree_flatten(self):
        children = (
            self.ra,
            self.dec,
            self.e1,
            self.e2,
            self.weight,
            self.e1_noise,
            self.e2_noise,
            self.g1_true,
            self.g2_true,
            self.kappa_true,
            self.tomo_bin,
        )
        aux = (self.spin2, self.composition, self.reduced_shear)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        spin2, composition, reduced_shear = aux
        return cls(*children, spin2=spin2, composition=composition, reduced_shear=reduced_shear)


def rotate_ellipticity(
    e_mod: ArrayLike,
    key: jax.Array | None = None,
    *,
    rotation_angle: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Assign each ellipticity modulus `|e|` a uniform spin-2 orientation in `[0, 2*pi)`.

    Provide either an explicit JAX PRNG `key` or explicit `rotation_angle`
    (in radians, so `e_noise = |e| * exp(i * rotation_angle)`).
    """
    e_mod = jnp.asarray(e_mod)
    if (key is None) == (rotation_angle is None):
        raise ValueError("Provide exactly one of `key` or `rotation_angle`")
    if rotation_angle is None:
        angle = jax.random.uniform(
            key,
            shape=e_mod.shape,
            dtype=e_mod.dtype,
            minval=0.0,
            maxval=2.0 * math.pi,
        )
    else:
        angle = jnp.asarray(rotation_angle, dtype=e_mod.dtype)
        if angle.shape != e_mod.shape:
            raise ValueError(
                f"rotation_angle shape {angle.shape} does not match e_mod shape {e_mod.shape}"
            )
    return e_mod * jnp.cos(angle), e_mod * jnp.sin(angle)


def compose_ellipticity(
    e1_int: jax.Array,
    e2_int: jax.Array,
    g1: jax.Array,
    g2: jax.Array,
    *,
    composition: Composition = "seitz_schneider",
) -> tuple[jax.Array, jax.Array]:
    """Compose intrinsic ellipticity `(e1_int, e2_int)` with lensing shear `(g1, g2)`.

    With `composition="seitz_schneider"`, returns
    `(e_int + g) / (1 + conj(g) * e_int)`.
    With `composition="linear"`, returns `e_int + g`.
    """
    _check_composition(composition)
    dtype = jnp.result_type(e1_int, e2_int, g1, g2)
    e1_int = jnp.asarray(e1_int, dtype=dtype)
    e2_int = jnp.asarray(e2_int, dtype=dtype)
    g1 = jnp.asarray(g1, dtype=dtype)
    g2 = jnp.asarray(g2, dtype=dtype)
    if composition == "linear":
        return e1_int + g1, e2_int + g2
    e_c = jax.lax.complex(e1_int, e2_int)
    g_c = jax.lax.complex(g1, g2)
    obs = (e_c + g_c) / (1.0 + jnp.conj(g_c) * e_c)
    return jnp.real(obs), jnp.imag(obs)


def _normalize_alms(
    kappa_alm: jax.Array | None,
    shear_alm: jax.Array | None,
    lmax: int | None,
    reduced_shear: bool,
) -> tuple[jax.Array | None, jax.Array, int, int]:
    """Normalize `(kappa_alm, shear_alm)` to `(nbins, nalm)` and `(nbins, 2, nalm)`."""
    if kappa_alm is None and shear_alm is None:
        raise ValueError("Provide at least one of `kappa_alm` or `shear_alm`")
    if reduced_shear and kappa_alm is None:
        raise ValueError("reduced_shear=True requires `kappa_alm`")

    kap_2d: jax.Array | None = None
    if kappa_alm is not None:
        kap = jnp.asarray(kappa_alm)
        if kap.ndim == 1:
            kap_2d = kap[None, :]
        elif kap.ndim == 2:
            kap_2d = kap
        else:
            raise ValueError(f"Expected kappa_alm with 1 or 2 dims, got shape {kap.shape}")
        if lmax is None:
            lmax = sht.alm_size_to_lmax(kap_2d.shape[-1])

    if shear_alm is not None:
        sh = jnp.asarray(shear_alm)
        if sh.ndim == 2:
            sh_3d = sh[None, :, :]
        elif sh.ndim == 3:
            sh_3d = sh
        else:
            raise ValueError(f"Expected shear_alm with 2 or 3 dims, got shape {sh.shape}")
        if sh_3d.shape[1] != 2:
            raise ValueError(f"Expected shear_alm spin axis of length 2, got {sh_3d.shape}")
        if lmax is None:
            lmax = sht.alm_size_to_lmax(sh_3d.shape[-1])
        if kap_2d is not None and sh_3d.shape[0] != kap_2d.shape[0]:
            raise ValueError(
                f"kappa_alm nbins ({kap_2d.shape[0]}) != shear_alm nbins ({sh_3d.shape[0]})"
            )
    else:
        assert kap_2d is not None and lmax is not None
        sh_3d = jnp.stack(
            [lensing.kappa_alm_to_shear_alm(kap_2d[b], lmax=lmax) for b in range(kap_2d.shape[0])],
            axis=0,
        )

    assert lmax is not None
    nbins = sh_3d.shape[0]
    return kap_2d, sh_3d, nbins, int(lmax)


def _eval_bins(
    kap_2d: jax.Array | None,
    sh_3d: jax.Array,
    ra: jax.Array,
    dec: jax.Array,
    tomo_bin: jax.Array | np.ndarray | None,
    nbins: int,
    lmax: int,
    epsilon: float | None,
    nthreads: int,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
    """Evaluate per-bin `(kappa, gamma1_hp, gamma2_hp)` at galaxy positions."""
    n_pts = ra.shape[0]
    rdtype = sht._real_dtype(sh_3d.dtype)
    if nbins == 1 and tomo_bin is None:
        gamma_hp = sht.synthesis_points(
            sh_3d[0], ra, dec, lmax=lmax, spin=2, epsilon=epsilon, nthreads=nthreads
        )
        kappa = (
            sht.synthesis_points(
                kap_2d[0], ra, dec, lmax=lmax, spin=0, epsilon=epsilon, nthreads=nthreads
            )
            if kap_2d is not None
            else None
        )
        return kappa, gamma_hp[0], gamma_hp[1]

    if isinstance(tomo_bin, jax.core.Tracer):
        raise ValueError("tomo_bin must be a concrete array for multi-bin painting")
    bin_np = np.asarray(tomo_bin, dtype=np.int64)
    if bin_np.shape != (n_pts,):
        raise ValueError(f"Expected tomo_bin shape {(n_pts,)}, got {bin_np.shape}")
    if n_pts > 0 and (int(bin_np.min()) < 0 or int(bin_np.max()) >= nbins):
        raise ValueError(f"tomo_bin entries must lie in [0, {nbins - 1}]")

    g1 = jnp.zeros(n_pts, dtype=rdtype)
    g2 = jnp.zeros(n_pts, dtype=rdtype)
    kappa_out = jnp.zeros(n_pts, dtype=rdtype) if kap_2d is not None else None

    for b in range(nbins):
        idx = np.flatnonzero(bin_np == b)
        if idx.size == 0:
            continue
        ra_b = ra[idx]
        dec_b = dec[idx]
        gamma_b = sht.synthesis_points(
            sh_3d[b], ra_b, dec_b, lmax=lmax, spin=2, epsilon=epsilon, nthreads=nthreads
        )
        g1 = g1.at[idx].set(gamma_b[0], unique_indices=True)
        g2 = g2.at[idx].set(gamma_b[1], unique_indices=True)
        if kap_2d is not None and kappa_out is not None:
            kap_b = sht.synthesis_points(
                kap_2d[b], ra_b, dec_b, lmax=lmax, spin=0, epsilon=epsilon, nthreads=nthreads
            )
            kappa_out = kappa_out.at[idx].set(kap_b, unique_indices=True)

    return kappa_out, g1, g2


def _add_intrinsic_shear(
    e1: jax.Array,
    e2: jax.Array,
    intrinsic_shear: tuple[jax.Array, jax.Array] | None,
    sign: float,
) -> tuple[jax.Array, jax.Array]:
    """Add an intrinsic shear given in the HEALPix convention to rotated shape noise."""
    if intrinsic_shear is None:
        return e1, e2
    g1_i, g2_i = intrinsic_shear
    return e1 + jnp.asarray(g1_i, dtype=e1.dtype), e2 + sign * jnp.asarray(g2_i, dtype=e2.dtype)


def _paint_block(
    ra: jax.Array,
    dec: jax.Array,
    e_mod: jax.Array,
    weight: jax.Array,
    kap_2d: jax.Array | None,
    sh_3d: jax.Array,
    tomo_bin: jax.Array | np.ndarray | None,
    nbins: int,
    lmax: int,
    key: jax.Array | None,
    rotation_angle: ArrayLike | None,
    reduced_shear: bool,
    composition: Composition,
    spin2: Spin2Convention,
    sign: float,
    epsilon: float | None,
    nthreads: int,
    intrinsic_shear: tuple[ArrayLike, ArrayLike] | None,
) -> PaintedCatalog:
    rdtype = sht._real_dtype(sh_3d.dtype)
    e_mod_j = jnp.asarray(e_mod, dtype=rdtype)
    weight_j = jnp.asarray(weight, dtype=rdtype)
    kappa, g1_hp, g2_hp = _eval_bins(
        kap_2d, sh_3d, ra, dec, tomo_bin, nbins, lmax, epsilon, nthreads
    )
    g1 = g1_hp
    g2 = sign * g2_hp
    if reduced_shear:
        assert kappa is not None
        inv_one_minus_k = 1.0 / (1.0 - kappa)
        g1 = g1 * inv_one_minus_k
        g2 = g2 * inv_one_minus_k

    e1_noise, e2_noise = rotate_ellipticity(e_mod_j, key=key, rotation_angle=rotation_angle)
    e1_int, e2_int = _add_intrinsic_shear(e1_noise, e2_noise, intrinsic_shear, sign)
    e1_obs, e2_obs = compose_ellipticity(e1_int, e2_int, g1, g2, composition=composition)
    tomo_out = None if tomo_bin is None else jnp.asarray(tomo_bin)
    return PaintedCatalog(
        ra=ra,
        dec=dec,
        e1=e1_obs,
        e2=e2_obs,
        weight=weight_j,
        e1_noise=e1_noise,
        e2_noise=e2_noise,
        g1_true=g1,
        g2_true=g2,
        kappa_true=kappa,
        tomo_bin=tomo_out,
        spin2=spin2,
        composition=composition,
        reduced_shear=reduced_shear,
    )


@functools.partial(jax.jit, static_argnames=("reduced_shear", "composition", "sign"))
def _compose_chunk(
    g1_hp: jax.Array,
    g2_hp: jax.Array,
    kappa: jax.Array | None,
    e_mod: jax.Array,
    key: jax.Array | None,
    rotation_angle: jax.Array | None,
    intrinsic_shear: tuple[jax.Array, jax.Array] | None,
    *,
    reduced_shear: bool,
    composition: Composition,
    sign: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    g1 = g1_hp
    g2 = sign * g2_hp
    if reduced_shear:
        assert kappa is not None
        inv_one_minus_k = 1.0 / (1.0 - kappa)
        g1 = g1 * inv_one_minus_k
        g2 = g2 * inv_one_minus_k
    e1_n, e2_n = rotate_ellipticity(e_mod, key=key, rotation_angle=rotation_angle)
    e1_i, e2_i = _add_intrinsic_shear(e1_n, e2_n, intrinsic_shear, sign)
    e1_o, e2_o = compose_ellipticity(e1_i, e2_i, g1, g2, composition=composition)
    return e1_o, e2_o, e1_n, e2_n, g1, g2


# @sc [decision:galaxies_and_survey.shear_composition]
def paint_sources(
    ra: ArrayLike,
    dec: ArrayLike,
    e_mod: ArrayLike,
    weight: ArrayLike | None = None,
    *,
    kappa_alm: ArrayLike | None = None,
    shear_alm: ArrayLike | None = None,
    tomo_bin: ArrayLike | None = None,
    key: jax.Array | None = None,
    rotation_angle: ArrayLike | None = None,
    reduced_shear: bool = True,
    composition: Composition = "seitz_schneider",
    spin2: Spin2Convention = "IAU",
    lmax: int | None = None,
    epsilon: float | None = None,
    nthreads: int = 1,
    block_size: int | None = None,
    intrinsic_shear: tuple[ArrayLike, ArrayLike] | None = None,
    device: str = "auto",
) -> PaintedCatalog:
    """Paint off-grid lensing shear onto real galaxy positions and ellipticity moduli.

    Pure function with explicit PRNG `key` (or explicit `rotation_angle`) and no
    hidden RNG. Differentiable with respect to `kappa_alm`, `shear_alm`, and
    `e_mod` when `block_size is None` (or `block_size >= N`).

    Parameters
    ----------
    ra, dec
        1D ICRS positions in degrees (`float64` recommended). The fields are evaluated
        here, so these must be the positions the galaxies keep: for a lensed catalogue,
        the observed positions (move galaxies first, e.g. `raytrace.lens_positions`,
        then paint), not the true positions they were drawn at.
    e_mod
        1D intrinsic ellipticity moduli `|e|` of length `N`.
    weight
        Optional 1D galaxy weights of length `N` (defaults to ones).
    kappa_alm
        Convergence `alm` of shape `(nalm,)` or `(nbins, nalm)`. If `shear_alm`
        is omitted, pure-E shear `alm`s are computed via
        `lensing.kappa_alm_to_shear_alm`.
    shear_alm
        Optional spin-2 `[E, B]` `alm` of shape `(2, nalm)` or `(nbins, 2, nalm)`.
    tomo_bin
        Optional 1D integer bin index in `0..nbins-1` (required if `nbins > 1`).
    key
        Explicit JAX PRNG key for uniform spin-2 rotation of `e_mod`.
    rotation_angle
        Explicit spin-2 rotation angles in radians (`[0, 2*pi)`), mutually
        exclusive with `key`.
    reduced_shear
        If `True` (default), compute `g = gamma / (1 - kappa)`; if `False`, use
        `g = gamma`.
    composition
        `"seitz_schneider"` (default) or `"linear"`.
    spin2
        Typed spin-2 sign convention: `"IAU"` (default, `e2 = -gamma2_HEALPix`)
        or `"HEALPix"` (`e2 = +gamma2_HEALPix`).
    lmax
        Maximum multipole (inferred from `alm` if omitted).
    epsilon
        Accuracy target for `ducc0.sht.synthesis_general` (defaults to `1e-10`
        for float64 and `1e-5` for float32).
    nthreads
        Number of threads passed to `ducc0`.
    block_size
        Row-chunk size for bounded-memory painting of large catalogues.
        Defaults to `None` (one `sht.synthesis_points` call per tomographic
        bin, differentiable end-to-end and fastest on production nodes). When
        a finite `block_size < N` is set, the Legendre transform and azimuthal
        FFT onto the oversampled sphere planes run once per tomographic bin
        via `sht.prepare_synthesis_points` and only the local NUFFT
        interpolation streams across row blocks into pre-allocated NumPy
        arrays, folding `key` with the block index via `jax.random.fold_in`.
    intrinsic_shear
        Optional per-galaxy intrinsic-alignment shear `(gamma1_I, gamma2_I)` in
        the HEALPix convention (`alignments.intrinsic_shear_at`), added to the
        rotated shape noise before the lensing shear is composed with it.
    """
    sign = _spin2_sign(spin2)
    _check_composition(composition)
    if (key is None) == (rotation_angle is None):
        raise ValueError("Provide exactly one of `key` or `rotation_angle`")

    kap_2d, sh_3d, nbins, lmax_val = _normalize_alms(kappa_alm, shear_alm, lmax, reduced_shear)
    if nbins > 1 and tomo_bin is None:
        raise ValueError("`tomo_bin` is required when painting multiple source bins")

    n_pts = int(np.shape(ra)[0])
    if np.shape(dec) != (n_pts,) or np.shape(e_mod) != (n_pts,):
        raise ValueError("ra, dec, and e_mod must be 1D arrays of equal length")
    if weight is not None and np.shape(weight) != (n_pts,):
        raise ValueError(f"weight shape {np.shape(weight)} does not match length {n_pts}")
    if rotation_angle is not None and np.shape(rotation_angle) != (n_pts,):
        raise ValueError(
            f"rotation_angle shape {np.shape(rotation_angle)} does not match length {n_pts}"
        )

    if block_size is not None and block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    rdtype = sht._real_dtype(sh_3d.dtype)
    resolved_dev = _gpu_sht.resolve_device(device)
    is_traced = any(
        isinstance(x, jax.core.Tracer)
        for x in (ra, dec, e_mod, weight, kap_2d, sh_3d, rotation_angle)
        if x is not None
    )

    # Eager GPU fast path: keep coordinates, angles, gather/scatter, fused spin-0+spin-2
    # NVRTC synthesis, 12-pt ES-sinc interpolation, and Seitz-Schneider composition in VRAM.
    if (
        resolved_dev == "gpu"
        and not is_traced
        and (epsilon is None or float(epsilon) >= 1e-5)
        and rdtype == jnp.float32
        and n_pts > 0
    ):
        ra_g = jnp.asarray(ra, dtype=jnp.float64)
        dec_g = jnp.asarray(dec, dtype=jnp.float64)
        e_mod_g = jnp.asarray(e_mod, dtype=rdtype)
        w_g = jnp.ones(n_pts, dtype=rdtype) if weight is None else jnp.asarray(weight, dtype=rdtype)
        if rotation_angle is not None:
            ang_g = jnp.asarray(rotation_angle, dtype=rdtype)
        elif block_size is None or block_size >= n_pts:
            ang_g = jax.random.uniform(
                key, shape=(n_pts,), dtype=rdtype, minval=0.0, maxval=2.0 * math.pi
            )
        else:
            ang_g = None

        intr_g = (
            None
            if intrinsic_shear is None
            else (
                jnp.asarray(intrinsic_shear[0], dtype=rdtype),
                jnp.asarray(intrinsic_shear[1], dtype=rdtype),
            )
        )

        bin_np = None if tomo_bin is None else np.asarray(tomo_bin, dtype=np.int64)
        if bin_np is not None:
            if bin_np.shape != (n_pts,):
                raise ValueError(f"Expected tomo_bin shape {(n_pts,)}, got {bin_np.shape}")
            if int(bin_np.min()) < 0 or int(bin_np.max()) >= nbins:
                raise ValueError(f"tomo_bin entries must lie in [0, {nbins - 1}]")

        if nbins == 1 and bin_np is None:
            kap_b, q_b, u_b = _gpu_sht.synthesis_points_kqu_gpu(
                kap_2d[0] if kap_2d is not None else None,
                sh_3d[0],
                ra_g,
                dec_g,
                lmax=lmax_val,
            )
            assert q_b is not None and u_b is not None
            e1_g, e2_g, e1n_g, e2n_g, g1_g, g2_g = _compose_chunk(
                q_b,
                u_b,
                kap_b if (reduced_shear and kap_b is not None) else None,
                e_mod_g,
                None if ang_g is not None else key,
                ang_g,
                intr_g,
                reduced_shear=reduced_shear,
                composition=composition,
                sign=sign,
            )
            return PaintedCatalog(
                ra=ra,
                dec=dec,
                e1=e1_g,
                e2=e2_g,
                weight=w_g,
                e1_noise=e1n_g,
                e2_noise=e2n_g,
                g1_true=g1_g,
                g2_true=g2_g,
                kappa_true=kap_b,
                tomo_bin=tomo_bin,
                spin2=spin2,
                composition=composition,
                reduced_shear=reduced_shear,
            )

        e1_g = jnp.empty(n_pts, dtype=rdtype)
        e2_g = jnp.empty(n_pts, dtype=rdtype)
        e1n_g = jnp.empty(n_pts, dtype=rdtype)
        e2n_g = jnp.empty(n_pts, dtype=rdtype)
        g1_g = jnp.empty(n_pts, dtype=rdtype)
        g2_g = jnp.empty(n_pts, dtype=rdtype)
        kap_g = jnp.empty(n_pts, dtype=rdtype) if kap_2d is not None else None
        bin_g = jnp.asarray(bin_np, dtype=jnp.int32)

        block_idx = 0
        for b in range(nbins):
            idx_g = jnp.nonzero(bin_g == b)[0]
            n_b = int(idx_g.shape[0])
            if n_b == 0:
                continue
            ra_b = ra_g[idx_g]
            dec_b = dec_g[idx_g]
            kap_b, q_b, u_b = _gpu_sht.synthesis_points_kqu_gpu(
                kap_2d[b] if kap_2d is not None else None,
                sh_3d[b],
                ra_b,
                dec_b,
                lmax=lmax_val,
            )
            assert q_b is not None and u_b is not None
            ang_b = None if ang_g is None else ang_g[idx_g]
            key_b = None if ang_b is not None else jax.random.fold_in(key, block_idx)
            block_idx += 1
            intr_b = None if intr_g is None else (intr_g[0][idx_g], intr_g[1][idx_g])
            e1_b, e2_b, e1n_b, e2n_b, g1_b, g2_b = _compose_chunk(
                q_b,
                u_b,
                kap_b if (reduced_shear and kap_b is not None) else None,
                e_mod_g[idx_g],
                key_b,
                ang_b,
                intr_b,
                reduced_shear=reduced_shear,
                composition=composition,
                sign=sign,
            )
            e1_g = e1_g.at[idx_g].set(e1_b, unique_indices=True)
            e2_g = e2_g.at[idx_g].set(e2_b, unique_indices=True)
            e1n_g = e1n_g.at[idx_g].set(e1n_b, unique_indices=True)
            e2n_g = e2n_g.at[idx_g].set(e2n_b, unique_indices=True)
            g1_g = g1_g.at[idx_g].set(g1_b, unique_indices=True)
            g2_g = g2_g.at[idx_g].set(g2_b, unique_indices=True)
            if kap_g is not None and kap_b is not None:
                kap_g = kap_g.at[idx_g].set(kap_b, unique_indices=True)
            del ra_b, dec_b, kap_b, q_b, u_b, e1_b, e2_b, e1n_b, e2n_b, g1_b, g2_b, idx_g

        return PaintedCatalog(
            ra=ra,
            dec=dec,
            e1=e1_g,
            e2=e2_g,
            weight=w_g,
            e1_noise=e1n_g,
            e2_noise=e2n_g,
            g1_true=g1_g,
            g2_true=g2_g,
            kappa_true=kap_g,
            tomo_bin=tomo_bin,
            spin2=spin2,
            composition=composition,
            reduced_shear=reduced_shear,
        )

    # Eager CPU fast path: avoids XLA multi-bin scatter copies, works on GPU hosts too, and keeps peak RSS compact.
    if (
        resolved_dev == "cpu"
        and not is_traced
        and (block_size is None or block_size >= n_pts)
        and n_pts > 0
    ):
        np_rdtype = np.dtype(rdtype)
        np_cdtype = np.dtype(np.complex64 if np_rdtype == np.float32 else np.complex128)
        eps = sht._default_epsilon(rdtype, epsilon)
        ra_np = np.asarray(ra, dtype=np.float64)
        dec_np = np.asarray(dec, dtype=np.float64)
        e_mod_np = np.asarray(e_mod, dtype=np_rdtype)
        w_arr = np.ones(n_pts, dtype=np_rdtype) if weight is None else np.asarray(weight, dtype=np_rdtype)
        ang_all = (
            np.asarray(rotation_angle, dtype=np_rdtype)
            if rotation_angle is not None
            else np.asarray(
                jax.random.uniform(key, shape=(n_pts,), dtype=rdtype, minval=0.0, maxval=2.0 * math.pi)
            )
        )
        e1_out = np.empty(n_pts, dtype=np_rdtype)
        e2_out = np.empty(n_pts, dtype=np_rdtype)
        e1_noise_out = np.empty(n_pts, dtype=np_rdtype)
        e2_noise_out = np.empty(n_pts, dtype=np_rdtype)
        g1_out = np.empty(n_pts, dtype=np_rdtype)
        g2_out = np.empty(n_pts, dtype=np_rdtype)
        kap_out = np.empty(n_pts, dtype=np_rdtype) if kap_2d is not None else None

        bin_np = None if tomo_bin is None else np.asarray(tomo_bin, dtype=np.int64)
        if bin_np is not None:
            if bin_np.shape != (n_pts,):
                raise ValueError(f"Expected tomo_bin shape {(n_pts,)}, got {bin_np.shape}")
            if int(bin_np.min()) < 0 or int(bin_np.max()) >= nbins:
                raise ValueError(f"tomo_bin entries must lie in [0, {nbins - 1}]")

        kap_np_all = None if kap_2d is None else np.asarray(kap_2d, dtype=np_cdtype)
        sh_np_all = np.asarray(sh_3d, dtype=np_cdtype)
        sign_r = np_rdtype.type(sign)
        one_r = np_rdtype.type(1.0)
        for b in range(nbins):
            idx = slice(None) if (nbins == 1 and bin_np is None) else np.flatnonzero(bin_np == b)
            n_b = n_pts if isinstance(idx, slice) else int(idx.size)
            if n_b == 0:
                continue
            loc_b = np.empty((n_b, 2), dtype=np.float64)
            ra_b = ra_np if isinstance(idx, slice) else ra_np[idx]
            dec_b = dec_np if isinstance(idx, slice) else dec_np[idx]
            np.subtract(90.0, dec_b, out=loc_b[:, 0])
            np.deg2rad(loc_b[:, 0], out=loc_b[:, 0])
            np.mod(ra_b, 360.0, out=loc_b[:, 1])
            np.deg2rad(loc_b[:, 1], out=loc_b[:, 1])
            if kap_np_all is not None and kap_out is not None:
                kap_b = ducc0.sht.synthesis_general(
                    alm=kap_np_all[b : b + 1], spin=0, lmax=lmax_val, mmax=lmax_val,
                    loc=loc_b, epsilon=eps, nthreads=int(nthreads),
                )[0]
                kap_out[idx] = kap_b
            else:
                kap_b = None
            gam_b = ducc0.sht.synthesis_general(
                alm=sh_np_all[b], spin=2, lmax=lmax_val, mmax=lmax_val,
                loc=loc_b, epsilon=eps, nthreads=int(nthreads),
            )
            del loc_b
            g1_b = gam_b[0]
            g2_b = gam_b[1] * sign_r
            if reduced_shear and kap_b is not None:
                inv_k = one_r / (one_r - kap_b)
                g1_b *= inv_k
                g2_b *= inv_k
            g1_out[idx] = g1_b
            g2_out[idx] = g2_b
            em_b = e_mod_np[idx]
            ang_b = ang_all[idx]
            e1n_b = em_b * np.cos(ang_b)
            e2n_b = em_b * np.sin(ang_b)
            e1_noise_out[idx] = e1n_b
            e2_noise_out[idx] = e2n_b
            if intrinsic_shear is not None:
                e1i_b = e1n_b + np.asarray(intrinsic_shear[0])[idx].astype(np_rdtype, copy=False)
                e2i_b = e2n_b + sign_r * np.asarray(intrinsic_shear[1])[idx].astype(np_rdtype, copy=False)
            else:
                e1i_b, e2i_b = e1n_b, e2n_b
            if composition == "linear":
                e1_out[idx] = e1i_b + g1_b
                e2_out[idx] = e2i_b + g2_b
            else:
                # Seitz-Schneider in real arithmetic (avoids complex temporary allocation)
                # (e + g) / (1 + conj(g) * e)
                re_num = e1i_b + g1_b
                im_num = e2i_b + g2_b
                re_den = one_r + g1_b * e1i_b + g2_b * e2i_b
                im_den = g1_b * e2i_b - g2_b * e1i_b
                inv_d2 = one_r / (re_den * re_den + im_den * im_den)
                e1_out[idx] = (re_num * re_den + im_num * im_den) * inv_d2
                e2_out[idx] = (im_num * re_den - re_num * im_den) * inv_d2
            del gam_b, kap_b

        return PaintedCatalog(
            ra=ra,
            dec=dec,
            e1=e1_out,
            e2=e2_out,
            weight=w_arr,
            e1_noise=e1_noise_out,
            e2_noise=e2_noise_out,
            g1_true=g1_out,
            g2_true=g2_out,
            kappa_true=kap_out,
            tomo_bin=tomo_bin,
            spin2=spin2,
            composition=composition,
            reduced_shear=reduced_shear,
        )

    if block_size is None or block_size >= n_pts:
        pos_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        ra_j = jnp.asarray(ra, dtype=pos_dtype)
        dec_j = jnp.asarray(dec, dtype=pos_dtype)
        w_j = jnp.ones(n_pts, dtype=rdtype) if weight is None else jnp.asarray(weight, dtype=rdtype)
        return _paint_block(
            ra_j,
            dec_j,
            jnp.asarray(e_mod, dtype=rdtype),
            w_j,
            kap_2d,
            sh_3d,
            tomo_bin,
            nbins,
            lmax_val,
            key,
            rotation_angle,
            reduced_shear,
            composition,
            spin2,
            sign,
            epsilon,
            nthreads,
            intrinsic_shear,
        )

    # Chunked streaming path: build the oversampled sphere plane(s) once per
    # tomographic bin (single Legendre + FFT stage) and stream only NUFFT
    # interpolation across row blocks. Evaluate kappa and gamma sequentially
    # per bin so only one field's plane(s) are live at a time.
    np_rdtype = np.dtype(rdtype)
    e1_out = np.empty(n_pts, dtype=np_rdtype)
    e2_out = np.empty(n_pts, dtype=np_rdtype)
    e1_noise_out = np.empty(n_pts, dtype=np_rdtype)
    e2_noise_out = np.empty(n_pts, dtype=np_rdtype)
    g1_out = np.empty(n_pts, dtype=np_rdtype)
    g2_out = np.empty(n_pts, dtype=np_rdtype)
    kap_out = np.empty(n_pts, dtype=np_rdtype) if kap_2d is not None else None
    w_arr = np.ones(n_pts, dtype=np_rdtype) if weight is None else np.asarray(weight, dtype=np_rdtype)

    if tomo_bin is None:
        bin_blocks: list[tuple[int, int, list[slice | np.ndarray]]] = [
            (
                0,
                n_pts,
                [slice(lo, min(lo + block_size, n_pts)) for lo in range(0, n_pts, block_size)],
            )
        ]
    else:
        if isinstance(tomo_bin, jax.core.Tracer):
            raise ValueError("tomo_bin must be a concrete array for multi-bin painting")
        bin_np = np.asarray(tomo_bin, dtype=np.int64)
        if bin_np.shape != (n_pts,):
            raise ValueError(f"Expected tomo_bin shape {(n_pts,)}, got {bin_np.shape}")
        if n_pts > 0 and (int(bin_np.min()) < 0 or int(bin_np.max()) >= nbins):
            raise ValueError(f"tomo_bin entries must lie in [0, {nbins - 1}]")
        bin_blocks = []
        for b in range(nbins):
            idx_b = np.flatnonzero(bin_np == b)
            if idx_b.size == 0:
                continue
            blocks_b: list[slice | np.ndarray] = [
                idx_b[lo : lo + block_size] for lo in range(0, idx_b.size, block_size)
            ]
            bin_blocks.append((b, int(idx_b.size), blocks_b))

    th_buf = np.empty(block_size, dtype=np.float64)
    ph_buf = np.empty(block_size, dtype=np.float64)
    psi_buf = np.zeros(block_size, dtype=np.float64)
    g1_buf = np.empty(block_size, dtype=np.float64)
    g2_buf = np.empty(block_size, dtype=np.float64)
    block_idx = 0

    for b, n_b, blocks_b in bin_blocks:
        if kap_2d is not None and kap_out is not None:
            prep_kap = sht.prepare_synthesis_points(
                kap_2d[b],
                lmax=lmax_val,
                spin=0,
                epsilon=epsilon,
                nthreads=nthreads,
                npoints_estimate=n_b,
            )
            for sel in blocks_b:
                n = (sel.stop - sel.start) if isinstance(sel, slice) else int(sel.size)
                th_v, ph_v = sht._ra_dec_to_theta_phi_np(
                    ra[sel], dec[sel], th_out=th_buf[:n], ph_out=ph_buf[:n]
                )
                sht._eval_prepared_theta_phi(prep_kap, th_v, ph_v, psi_buf[:n], (g1_buf,))
                kap_out[sel] = g1_buf[:n]
            del prep_kap

        prep_gam = sht.prepare_synthesis_points(
            sh_3d[b],
            lmax=lmax_val,
            spin=2,
            epsilon=epsilon,
            nthreads=nthreads,
            npoints_estimate=n_b,
        )
        for sel in blocks_b:
            n = (sel.stop - sel.start) if isinstance(sel, slice) else int(sel.size)
            th_v, ph_v = sht._ra_dec_to_theta_phi_np(
                ra[sel], dec[sel], th_out=th_buf[:n], ph_out=ph_buf[:n]
            )
            sht._eval_prepared_theta_phi(prep_gam, th_v, ph_v, psi_buf[:n], (g1_buf, g2_buf))

            key_blk = None if key is None else jax.random.fold_in(key, block_idx)
            ang_blk = (
                None
                if rotation_angle is None
                else jnp.asarray(rotation_angle[sel], dtype=rdtype)
            )
            block_idx += 1

            kap_blk = (
                jnp.asarray(kap_out[sel], dtype=rdtype)
                if (reduced_shear and kap_out is not None)
                else None
            )
            e1_b, e2_b, e1_n, e2_n, g1_b, g2_b = _compose_chunk(
                jnp.asarray(g1_buf[:n], dtype=rdtype),
                jnp.asarray(g2_buf[:n], dtype=rdtype),
                kap_blk,
                jnp.asarray(e_mod[sel], dtype=rdtype),
                key_blk,
                ang_blk,
                None
                if intrinsic_shear is None
                else (
                    jnp.asarray(np.asarray(intrinsic_shear[0])[sel], dtype=rdtype),
                    jnp.asarray(np.asarray(intrinsic_shear[1])[sel], dtype=rdtype),
                ),
                reduced_shear=reduced_shear,
                composition=composition,
                sign=sign,
            )
            g1_out[sel] = np.asarray(g1_b)
            g2_out[sel] = np.asarray(g2_b)
            e1_noise_out[sel] = np.asarray(e1_n)
            e2_noise_out[sel] = np.asarray(e2_n)
            e1_out[sel] = np.asarray(e1_b)
            e2_out[sel] = np.asarray(e2_b)
        del prep_gam

    return PaintedCatalog(
        ra=ra,
        dec=dec,
        e1=e1_out,
        e2=e2_out,
        weight=w_arr,
        e1_noise=e1_noise_out,
        e2_noise=e2_noise_out,
        g1_true=g1_out,
        g2_true=g2_out,
        kappa_true=kap_out,
        tomo_bin=tomo_bin,
        spin2=spin2,
        composition=composition,
        reduced_shear=reduced_shear,
    )


def _expand_sys_coeff(
    coeff: float | jax.Array,
    n_pts: int,
    tomo_bin: jax.Array | np.ndarray | None,
    dtype,
    name: str,
) -> jax.Array:
    """Resolve scalar, per-bin `(nbins,)`, or per-galaxy `(N,)` systematics coefficient."""
    arr = jnp.asarray(coeff, dtype=dtype)
    if arr.ndim == 0:
        return arr
    if arr.ndim != 1:
        raise ValueError(f"{name} must be scalar or 1D, got shape {arr.shape}")
    if arr.shape[0] == n_pts and tomo_bin is None:
        return arr
    if tomo_bin is not None:
        bins = jnp.asarray(tomo_bin, dtype=jnp.int32)
        if arr.shape[0] == n_pts and int(bins.shape[0]) == n_pts:
            # Ambiguous only if nbins == n_pts; prefer per-bin if indices fit.
            if not isinstance(bins, jax.core.Tracer) and int(np.max(bins)) < arr.shape[0]:
                return arr[bins]
            return arr
        return arr[bins]
    raise ValueError(
        f"{name} length {arr.shape[0]} does not match n_pts={n_pts} (supply `tomo_bin` for per-bin coefficients)"
    )


def _is_concrete_nonzero(val: float | jax.Array) -> bool:
    if isinstance(val, jax.core.Tracer):
        return False
    return bool(np.any(np.asarray(val) != 0.0))


def inject_systematics(
    e1: jax.Array,
    e2: jax.Array,
    *,
    psf: tuple[jax.Array, jax.Array] | None = None,
    alpha: float | jax.Array = 0.0,
    psf_residual: tuple[jax.Array, jax.Array] | None = None,
    beta: float | jax.Array = 0.0,
    psf_size_residual: tuple[jax.Array, jax.Array] | None = None,
    eta: float | jax.Array = 0.0,
    additive: tuple[float | jax.Array, float | jax.Array] = (0.0, 0.0),
    tomo_bin: jax.Array | np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Inject additive PSF leakage and constant/per-bin bias into catalogue shapes.

    Computes:
        e_inj = c + alpha * e_PSF + beta * de_PSF + eta * q_PSF
        e_obs = e + e_inj

    Pure JAX function, differentiable with respect to `(e1, e2)`, template
    arrays `(psf, psf_residual, psf_size_residual)`, and scalar, per-bin
    (`(nbins,)` with 0-indexed `tomo_bin`), or per-galaxy `(N,)` parameters
    `(alpha, beta, eta, additive)`.

    When a leakage coefficient is zero and its corresponding PSF template pair
    is omitted (`None`), that term contributes exact zero.

    Returns
    -------
    e1_obs, e2_obs, e1_injected, e2_injected
        Observed and injected ellipticity components of shape `(N,)`.
    """
    e1_j = jnp.asarray(e1)
    e2_j = jnp.asarray(e2)
    dtype = jnp.result_type(e1_j, e2_j)
    e1_j = e1_j.astype(dtype)
    e2_j = e2_j.astype(dtype)
    n_pts = int(e1_j.shape[0])
    if e1_j.ndim != 1 or e2_j.shape != (n_pts,):
        raise ValueError(f"e1 and e2 must be matching 1D arrays, got {e1_j.shape}, {e2_j.shape}")

    c1 = _expand_sys_coeff(additive[0], n_pts, tomo_bin, dtype, "additive[0]")
    c2 = _expand_sys_coeff(additive[1], n_pts, tomo_bin, dtype, "additive[1]")
    inj1 = jnp.broadcast_to(c1, (n_pts,)).astype(dtype)
    inj2 = jnp.broadcast_to(c2, (n_pts,)).astype(dtype)

    for coeff, template, name, tmpl_name in (
        (alpha, psf, "alpha", "psf"),
        (beta, psf_residual, "beta", "psf_residual"),
        (eta, psf_size_residual, "eta", "psf_size_residual"),
    ):
        if template is None:
            if _is_concrete_nonzero(coeff):
                raise ValueError(f"Non-zero {name} requires `{tmpl_name}`=(t1, t2)")
            continue
        t1 = jnp.asarray(template[0], dtype=dtype)
        t2 = jnp.asarray(template[1], dtype=dtype)
        if t1.shape != (n_pts,) or t2.shape != (n_pts,):
            raise ValueError(
                f"{tmpl_name} arrays must have shape {(n_pts,)}, got {t1.shape}, {t2.shape}"
            )
        c_vec = _expand_sys_coeff(coeff, n_pts, tomo_bin, dtype, name)
        inj1 = inj1 + c_vec * t1
        inj2 = inj2 + c_vec * t2

    return e1_j + inj1, e2_j + inj2, inj1, inj2


def _ang2pix_ring(ra: ArrayLike, dec: ArrayLike, nside: int) -> np.ndarray:
    ra_np = np.asarray(ra, dtype=np.float64)
    dec_np = np.asarray(dec, dtype=np.float64)
    theta = np.radians(90.0 - dec_np)
    phi = np.radians(np.mod(ra_np, 360.0))
    return ducc0.healpix.Healpix_Base(int(nside), "RING").ang2pix(np.column_stack([theta, phi]))


def per_galaxy(
    value: ArrayLike, tomo_bin: ArrayLike, n_gal: int, dtype
) -> Float[Array, "n_gal"]:
    """Broadcast a scalar, per-bin `(n_bins,)`, or per-galaxy `(n_gal,)` value to `(n_gal,)`."""
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_gal,))
    if arr.shape == (n_gal,):
        return arr
    return arr[jnp.asarray(tomo_bin, dtype=jnp.int32)]


# @sc [decision:spin2_convention,decision:galaxies_and_survey.shear_composition]
def paint_catalog(
    ra: ArrayLike,
    dec: ArrayLike,
    e_mod: ArrayLike,
    *,
    kappa_alm: ArrayLike,
    shear_alm: ArrayLike,
    tomo_bin: ArrayLike,
    rotation_angle: ArrayLike,
    intrinsic_shear: tuple[ArrayLike, ArrayLike] | None = None,
    weight: ArrayLike | None = None,
    reduced_shear: bool = True,
    composition: Composition = "seitz_schneider",
    spin2: Spin2Convention = "IAU",
    lmax: int | None = None,
    nthreads: int = 1,
    device: str = "auto",
) -> dict[str, Array]:
    """Paint off-grid lensing and intrinsic shear into the shared catalogue dict schema.

    Returns equal-length arrays with shapes and shears packed as `(n, 2)` under
    `e_int`, `gamma`, and `e`, alongside `ra`, `dec`, `kappa`, `weight`, and
    `tomo_bin`.
    """
    painted = paint_sources(
        ra,
        dec,
        e_mod,
        weight=weight,
        kappa_alm=kappa_alm,
        shear_alm=shear_alm,
        tomo_bin=tomo_bin,
        rotation_angle=rotation_angle,
        intrinsic_shear=intrinsic_shear,
        reduced_shear=reduced_shear,
        composition=composition,
        spin2=spin2,
        lmax=lmax,
        nthreads=nthreads,
        device=device,
    )
    return {
        "ra": jnp.asarray(painted.ra),
        "dec": jnp.asarray(painted.dec),
        "e_int": jnp.stack([painted.e1_noise, painted.e2_noise], axis=-1),
        "gamma": jnp.stack([painted.g1_true, painted.g2_true], axis=-1),
        "e": jnp.stack([painted.e1, painted.e2], axis=-1),
        "kappa": jnp.asarray(painted.kappa_true),
        "weight": jnp.asarray(painted.weight),
        "tomo_bin": jnp.asarray(painted.tomo_bin),
    }


def weighted_shear_maps(
    ra: Float[ArrayLike, "n_gal"],
    dec: Float[ArrayLike, "n_gal"],
    e: Float[ArrayLike, "n_gal 2"],
    weight: Float[ArrayLike, "n_gal"],
    tomo_bin: Int[ArrayLike, "n_gal"],
    nside: int,
    n_bins: int,
    *,
    response: ArrayLike = 1.0,
    spin2: Spin2Convention = "IAU",
) -> tuple[Float[Array, "n_bins 2 npix"], Float[Array, "n_bins"]]:
    """Bin catalogue ellipticities `e` `(n_gal, 2)` into HEALPix RING spin-2 shear maps.

    Returns `(maps, norms)` where `maps` has shape `(n_bins, 2, npix)` in the
    HEALPix spin-2 convention (`e2` sign flipped when `spin2 == "IAU"`) and
    `norms[b] = mean_b(response) * sum_b(weight) / npix` is the per-bin map
    normalisation factor.
    """
    npix = sht.nside2npix(int(nside))
    pix = jnp.asarray(_ang2pix_ring(ra, dec, nside), dtype=jnp.int32)
    tb = jnp.asarray(tomo_bin, dtype=jnp.int32)
    e_arr = jnp.asarray(e)
    dtype = e_arr.dtype
    n_gal = e_arr.shape[0]
    w = jnp.asarray(weight, dtype=dtype)
    resp = per_galaxy(response, tb, n_gal, dtype)
    sign = _spin2_sign(spin2)

    maps = []
    norms = []
    for b in range(int(n_bins)):
        w_b = jnp.where(tb == b, w, 0.0)
        w_sum = jnp.maximum(jnp.sum(w_b), 1e-30)
        r_mean = jnp.sum(w_b * resp) / w_sum
        norm = r_mean * (w_sum / npix)
        g1 = jnp.zeros(npix, dtype=dtype).at[pix].add(w_b * e_arr[:, 0]) / norm
        g2 = jnp.zeros(npix, dtype=dtype).at[pix].add(w_b * (sign * e_arr[:, 1])) / norm
        maps.append(jnp.stack([g1, g2], axis=0))
        norms.append(norm)
    return jnp.stack(maps, axis=0), jnp.stack(norms, axis=0)


def weighted_shear_variance(
    ra: Float[ArrayLike, "n_gal"],
    dec: Float[ArrayLike, "n_gal"],
    gal_var: ArrayLike,
    weight: Float[ArrayLike, "n_gal"],
    tomo_bin: Int[ArrayLike, "n_gal"],
    nside: int,
    n_bins: int,
    norms: Float[ArrayLike, "n_bins"],
) -> Float[Array, "n_bins npix"]:
    """Per-pixel shear-map variance `sum_{i in p} w_i^2 gal_var_i / norms[b]^2`."""
    npix = sht.nside2npix(int(nside))
    pix = jnp.asarray(_ang2pix_ring(ra, dec, nside), dtype=jnp.int32)
    tb = jnp.asarray(tomo_bin, dtype=jnp.int32)
    w = jnp.asarray(weight)
    dtype = w.dtype
    gv = per_galaxy(gal_var, tb, w.shape[0], dtype)
    norms_j = jnp.asarray(norms, dtype=dtype)

    out = []
    for b in range(int(n_bins)):
        w_b = jnp.where(tb == b, w, 0.0)
        v_b = jnp.zeros(npix, dtype=dtype).at[pix].add((w_b * w_b) * gv) / (norms_j[b] ** 2)
        out.append(v_b)
    return jnp.stack(out, axis=0)


# ---------------------------------------------------------------------------
# Survey footprint rotations, intrinsic shape sampling, and photo-z errors
# ---------------------------------------------------------------------------


def rotate_positions(
    ra: ArrayLike,
    dec: ArrayLike,
    rotation: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate ICRS `(ra, dec)` positions in degrees by a 3x3 SO(3) matrix `rotation`.

    Returns `(ra_rot, dec_rot, psi)` where `ra_rot` in `[0, 360)` and `dec_rot`
    in `[-90, 90]` are in degrees, and `psi` (radians) is the exact spherical
    parallel-transport tangent-frame rotation angle defined by:

        R @ e_north(ra, dec) = cos(psi) * e_north(ra_rot, dec_rot)
                             + sin(psi) * e_east(ra_rot, dec_rot)

    A spin-2 shear `(g1, g2)` in the North/East frame transforms under the
    rotation by angle `2 * psi`.
    """
    R = np.asarray(rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got shape {R.shape}")
    ra_rad = np.radians(np.asarray(ra, dtype=np.float64))
    dec_rad = np.radians(np.asarray(dec, dtype=np.float64))
    ca, sa = np.cos(ra_rad), np.sin(ra_rad)
    cd, sd = np.cos(dec_rad), np.sin(dec_rad)

    # Unit position vector n and local North tangent vector e_north
    nx, ny, nz = cd * ca, cd * sa, sd
    ex, ey, ez = -sd * ca, -sd * sa, cd

    rx = R[0, 0] * nx + R[0, 1] * ny + R[0, 2] * nz
    ry = R[1, 0] * nx + R[1, 1] * ny + R[1, 2] * nz
    rz = np.clip(R[2, 0] * nx + R[2, 1] * ny + R[2, 2] * nz, -1.0, 1.0)

    dec_p = np.arcsin(rz)
    ra_p = np.mod(np.arctan2(ry, rx), 2.0 * math.pi)

    # Transported North vector R @ e_north
    tex = R[0, 0] * ex + R[0, 1] * ey + R[0, 2] * ez
    tey = R[1, 0] * ex + R[1, 1] * ey + R[1, 2] * ez
    tez = R[2, 0] * ex + R[2, 1] * ey + R[2, 2] * ez

    # Local North and East basis at rotated position (ra_p, dec_p)
    cap, sap = np.cos(ra_p), np.sin(ra_p)
    cdp, sdp = np.cos(dec_p), np.sin(dec_p)
    cos_psi = tex * (-sdp * cap) + tey * (-sdp * sap) + tez * cdp
    sin_psi = tex * (-sap) + tey * cap
    psi = np.arctan2(sin_psi, cos_psi)
    return np.degrees(ra_p), np.degrees(dec_p), psi


def _random_so3(key: jax.Array, n: int) -> np.ndarray:
    """Draw `n` Haar-uniform SO(3) rotation matrices from a JAX PRNG `key`."""
    q = np.array(jax.random.normal(key, (n, 4), dtype=jnp.float64), copy=True)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def random_placements(
    ra: ArrayLike,
    dec: ArrayLike,
    n: int,
    key: jax.Array,
    *,
    gap_deg: float = 10.0,
    nside: int = 32,
    max_tries: int = 5000,
) -> np.ndarray:
    """Find `n` non-overlapping rotated placements of footprint `(ra, dec)` on the sphere.

    Represents the footprint on a coarse HEALPix grid (`nside`) dilated by
    `gap_deg`, then draws Haar-uniform SO(3) rotations from `key` until `n`
    mutually disjoint placements are accepted. Returns `(n, 3, 3)` rotation
    matrices suitable for `rotate_positions`.
    """
    n_req = int(n)
    if n_req <= 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    hpx = ducc0.healpix.Healpix_Base(int(nside), "RING")
    npix = 12 * int(nside) * int(nside)
    pix_occ = np.unique(_ang2pix_ring(ra, dec, nside))
    ptg_occ = hpx.pix2ang(pix_occ)  # (M, 2) (theta, phi)
    st, ct = np.sin(ptg_occ[:, 0]), np.cos(ptg_occ[:, 0])
    vecs = np.column_stack([st * np.cos(ptg_occ[:, 1]), st * np.sin(ptg_occ[:, 1]), ct])

    # Precompute all coarse pixel unit vectors to test dilated angular separation cleanly.
    all_ptg = hpx.pix2ang(np.arange(npix, dtype=np.int64))
    ast, act = np.sin(all_ptg[:, 0]), np.cos(all_ptg[:, 0])
    all_vecs = np.column_stack([ast * np.cos(all_ptg[:, 1]), ast * np.sin(all_ptg[:, 1]), act])
    cos_gap = math.cos(math.radians(float(gap_deg)))

    # Mask of coarse pixels within gap_deg of any occupied pixel of the unrotated footprint.
    # For a candidate R, the rotated occupied pixels are R @ vecs; two placements collide
    # iff any rotated occupied pixel of one lies inside the dilated mask of another.
    base_dilated = (all_vecs @ vecs.T).max(axis=1) >= cos_gap
    base_dil_vecs = all_vecs[base_dilated]

    accepted_R: list[np.ndarray] = []
    accepted_masks: list[np.ndarray] = []
    batch = max(64, n_req * 16)
    tries = 0
    k_cur = key
    while len(accepted_R) < n_req and tries < max_tries:
        k_cur, k_draw = jax.random.split(k_cur)
        cands = _random_so3(k_draw, batch)
        for R in cands:
            tries += 1
            rot_vecs = vecs @ R.T
            rot_ang = np.column_stack(
                [np.arccos(np.clip(rot_vecs[:, 2], -1.0, 1.0)), np.mod(np.arctan2(rot_vecs[:, 1], rot_vecs[:, 0]), 2.0 * math.pi)]
            )
            rot_pix = np.unique(hpx.ang2pix(rot_ang))
            if any(np.any(m[rot_pix]) for m in accepted_masks):
                if tries >= max_tries:
                    break
                continue
            # Dilated footprint mask of this accepted placement
            rot_dil = base_dil_vecs @ R.T
            rot_dil_ang = np.column_stack(
                [np.arccos(np.clip(rot_dil[:, 2], -1.0, 1.0)), np.mod(np.arctan2(rot_dil[:, 1], rot_dil[:, 0]), 2.0 * math.pi)]
            )
            mask = np.zeros(npix, dtype=bool)
            mask[hpx.ang2pix(rot_dil_ang)] = True
            accepted_R.append(R)
            accepted_masks.append(mask)
            if len(accepted_R) == n_req or tries >= max_tries:
                break
    if len(accepted_R) < n_req:
        raise RuntimeError(
            f"Could only place {len(accepted_R)} of {n_req} non-overlapping footprints "
            f"with gap_deg={gap_deg} in {max_tries} tries"
        )
    return np.stack(accepted_R, axis=0)


def sample_intrinsic_ellipticity(
    count: int,
    sigma_e: float | ArrayLike,
    key: jax.Array,
    *,
    dtype=jnp.float64,
) -> tuple[jax.Array, jax.Array]:
    """Sample intrinsic ellipticities `(e1, e2)` inside `|e| < 1` with per-component RMS `sigma_e`.

    Uses the hyperbolic-tangent normal distribution matching `glass.ellipticity_intnorm`:
    draws complex Gaussian `eta ~ CN(0, sigma_eta^2)` and maps `e = eta * tanh(|eta|/2) / |eta|`
    so `|e| < 1` strictly without rejection and `std(e1) = std(e2) = sigma_e`.
    Requires `0 <= sigma_e < 1 / sqrt(2)`.
    """
    n = int(count)
    rdtype = jnp.dtype(dtype)
    sig = jnp.asarray(sigma_e, dtype=rdtype)
    if not isinstance(sig, jax.core.Tracer):
        s_np = np.asarray(sig)
        if np.any((s_np < 0.0) | (s_np >= math.sqrt(0.5))):
            raise ValueError("sigma_e must lie in [0, 1/sqrt(2))")
    sig_eta = sig * jnp.sqrt((8.0 + 5.0 * sig * sig) / (2.0 - 4.0 * sig * sig))
    z = jax.random.normal(key, (2, n), dtype=rdtype) * sig_eta
    r = jnp.hypot(z[0], z[1])
    scale = jnp.where(r > 0.0, jnp.tanh(0.5 * r) / jnp.where(r > 0.0, r, 1.0), 1.0)
    return z[0] * scale, z[1] * scale


def gaussian_photoz(
    z_true: ArrayLike,
    sigma_0: float | ArrayLike,
    key: jax.Array,
    *,
    lower: float | ArrayLike | None = 0.0,
    upper: float | ArrayLike | None = None,
    max_rounds: int = 32,
) -> jax.Array:
    """Sample photometric redshifts `z_phot ~ N(z_true, (1 + z_true) * sigma_0)` truncated to `[lower, upper]`.

    Matches `glass.gaussian_phz` using vectorized rejection sampling driven by an
    explicit JAX PRNG `key`.
    """
    z = jnp.asarray(z_true, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    sig = (1.0 + z) * jnp.asarray(sigma_0, dtype=z.dtype)
    lo = jnp.asarray(-math.inf if lower is None else lower, dtype=z.dtype)
    hi = jnp.asarray(math.inf if upper is None else upper, dtype=z.dtype)
    if not any(isinstance(x, jax.core.Tracer) for x in (lo, hi)):
        if np.any(np.asarray(lo) >= np.asarray(hi)):
            raise ValueError("gaussian_photoz requires lower < upper")

    k_cur, k0 = jax.random.split(key)
    z_phot = z + sig * jax.random.normal(k0, z.shape, dtype=z.dtype)
    bad = (z_phot < lo) | (z_phot > hi)

    def cond(state):
        _, _, bad_s, it = state
        return jnp.any(bad_s) & (it < max_rounds)

    def body(state):
        zp, k_s, bad_s, it = state
        k_next, k_draw = jax.random.split(k_s)
        cand = z + sig * jax.random.normal(k_draw, z.shape, dtype=z.dtype)
        zp_new = jnp.where(bad_s, cand, zp)
        bad_new = (zp_new < lo) | (zp_new > hi)
        return (zp_new, k_next, bad_new, it + 1)

    z_phot, _, _, _ = jax.lax.while_loop(cond, body, (z_phot, k_cur, bad, jnp.int32(0)))
    return jnp.clip(z_phot, lo, hi)
