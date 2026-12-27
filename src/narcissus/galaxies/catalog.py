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
import math
from typing import Literal

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Int
import numpy as np

from ..contracts import Spin2Convention
from ..fields import _gpu_sht, lensing, sht

Composition = Literal["seitz_schneider", "linear"]


def _spin2_sign(spin2: Spin2Convention | str) -> float:
    """Sign of the second component relative to HEALPix."""
    return -1.0 if Spin2Convention.parse(spin2) is Spin2Convention.IAU else 1.0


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
    the second component relative to `"HEALPix"`). `(g1_true, g2_true)` is the shear
    applied to the shapes: `gamma / (1 - kappa)` if `reduced_shear`, else `gamma`.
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

    def as_dict(self) -> dict[str, Array]:
        """The true catalogue `c` that the observation stages take (`docs/recipes.md`).

        Shapes and shears are `(n, 2)` arrays: `e_int`, `gamma` and `e`. `gamma` is the shear, not
        the reduced shear `gamma / (1 - kappa)`, which each observer forms itself.
        `kappa` and `tomo_bin` are left out if the catalogue was painted without them.
        """
        gamma = jnp.stack([self.g1_true, self.g2_true], axis=-1)
        if self.reduced_shear:
            gamma = gamma * (1.0 - jnp.asarray(self.kappa_true))[:, None]
        out = {
            "ra": self.ra,
            "dec": self.dec,
            "e_int": jnp.stack([self.e1_noise, self.e2_noise], axis=-1),
            "gamma": gamma,
            "e": jnp.stack([self.e1, self.e2], axis=-1),
            "kappa": self.kappa_true,
            "weight": self.weight,
            "tomo_bin": self.tomo_bin,
        }
        return {name: jnp.asarray(value) for name, value in out.items() if value is not None}


_COLUMNS = ("e1", "e2", "e1_noise", "e2_noise", "g1_true", "g2_true")


def _compose(e1, e2, g1, g2, composition: Composition):
    """`compose_ellipticity` in real arithmetic, for NumPy or JAX arrays."""
    if composition == "linear":
        return e1 + g1, e2 + g2
    # (e + g) / (1 + conj(g) e)
    re_num, im_num = e1 + g1, e2 + g2
    re_den, im_den = 1.0 + g1 * e1 + g2 * e2, g1 * e2 - g2 * e1
    norm = 1.0 / (re_den * re_den + im_den * im_den)
    return (re_num * re_den + im_num * im_den) * norm, (im_num * re_den - re_num * im_den) * norm


def compose_ellipticity(
    e1_int: ArrayLike,
    e2_int: ArrayLike,
    g1: ArrayLike,
    g2: ArrayLike,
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
    return _compose(*(jnp.asarray(x, dtype=dtype) for x in (e1_int, e2_int, g1, g2)), composition)


def _shapes(xp, kappa, gamma1, gamma2, e_mod, angle, intrinsic, reduced_shear: bool, composition: Composition, sign: float):
    """The `_COLUMNS` of a catalogue from HEALPix `gamma` at the galaxies, on arrays of the module `xp`."""
    g1, g2 = gamma1, sign * gamma2
    if reduced_shear:
        g1, g2 = g1 / (1.0 - kappa), g2 / (1.0 - kappa)
    n1, n2 = e_mod * xp.cos(angle), e_mod * xp.sin(angle)
    e1, e2 = n1, n2
    if intrinsic is not None:
        e1, e2 = n1 + intrinsic[0], n2 + sign * intrinsic[1]
    return (*_compose(e1, e2, g1, g2, composition), n1, n2, g1, g2)


_shapes_jit = jax.jit(_shapes, static_argnames=("xp", "reduced_shear", "composition", "sign"))


def _normalize_alms(
    kappa_alm: ArrayLike | None,
    shear_alm: ArrayLike | None,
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


def _paint_traced(kap, shear, ra, dec, e_mod, angle, intrinsic, rows, lmax, epsilon, nthreads, shape_args):
    """Fields and shapes as differentiable JAX arrays."""
    n = ra.shape[0]
    rdtype = sht._real_dtype(shear.dtype)

    def at_galaxies(alm, spin):
        def one(b, pos):
            return sht.synthesis_points(alm[b], *pos, lmax=lmax, spin=spin, epsilon=epsilon, nthreads=nthreads)

        if rows is None:
            return one(0, (ra, dec))
        out = jnp.zeros((n,) if spin == 0 else (2, n), dtype=rdtype)
        for b, idx in enumerate(rows):
            if idx.size:
                out = out.at[..., idx].set(one(b, (ra[idx], dec[idx])), unique_indices=True)
        return out

    kappa = None if kap is None else at_galaxies(kap, 0)
    gamma = at_galaxies(shear, 2)
    return kappa, _shapes(jnp, kappa, gamma[0], gamma[1], e_mod, angle, intrinsic, *shape_args)


def _paint_gpu(kap, shear, ra, dec, e_mod, angle, intrinsic, rows, lmax, shape_args):
    """Fields and shapes in device memory, one tomographic bin at a time."""

    def one(b, idx):
        kappa, q, u = _gpu_sht.synthesis_points_kqu_gpu(
            None if kap is None else kap[b], shear[b], ra[idx], dec[idx], lmax=lmax
        )
        ia = None if intrinsic is None else (intrinsic[0][idx], intrinsic[1][idx])
        return kappa, _shapes_jit(jnp, kappa, q, u, e_mod[idx], angle[idx], ia, *shape_args)

    if rows is None:
        return one(0, slice(None))
    kappa = None if kap is None else jnp.empty(ra.shape[0], dtype=jnp.float32)
    cols = [jnp.empty(ra.shape[0], dtype=jnp.float32) for _ in _COLUMNS]
    for b, idx in enumerate(rows):
        if idx.size:
            idx = jnp.asarray(idx)
            kappa_b, cols_b = one(b, idx)
            if kap is not None:
                kappa = kappa.at[idx].set(kappa_b, unique_indices=True)
            cols = [c.at[idx].set(v, unique_indices=True) for c, v in zip(cols, cols_b)]
    return kappa, cols


def _paint_cpu(kap, shear, ra, dec, e_mod, angle, intrinsic, rows, lmax, epsilon, nthreads, block_size, shape_args):
    """Fields and shapes in NumPy, one tomographic bin and one block of rows at a time."""
    n = ra.shape[0]
    size = max(n, 1) if block_size is None else block_size

    def evaluator(alm, spin, blocks, n_bin):
        if len(blocks) == 1:
            return lambda r, d: ducc0.sht.synthesis_general(
                alm=alm, spin=spin, lmax=lmax, mmax=lmax, loc=np.column_stack(sht._ra_dec_to_theta_phi_np(r, d)),
                epsilon=epsilon, nthreads=nthreads,
            )
        # one Legendre transform for all blocks; only the interpolation streams
        prep = sht.prepare_synthesis_points(
            alm, lmax=lmax, spin=spin, epsilon=epsilon, nthreads=nthreads,
            npoints_estimate=n_bin,
        )
        return lambda r, d: sht.eval_prepared_points(prep, r, d)

    kappa = None if kap is None else np.empty(n, dtype=e_mod.dtype)
    cols = [np.empty(n, dtype=e_mod.dtype) for _ in _COLUMNS]
    for b, idx in enumerate([None] if rows is None else rows):
        n_b = n if idx is None else idx.size
        cuts = [slice(lo, min(lo + size, n_b)) for lo in range(0, n_b, size)]
        blocks = cuts if idx is None else [idx[c] for c in cuts]
        if not blocks:
            continue
        # one field after the other, so that only one is in memory on the oversampled sphere
        if kap is not None:
            evaluate = evaluator(kap[b : b + 1], 0, blocks, n_b)
            for sel in blocks:
                kappa[sel] = evaluate(ra[sel], dec[sel])[0]
        evaluate = evaluator(shear[b], 2, blocks, n_b)
        for sel in blocks:
            gamma = evaluate(ra[sel], dec[sel])
            ia = None if intrinsic is None else (intrinsic[0][sel], intrinsic[1][sel])
            values = _shapes(np, None if kap is None else kappa[sel], gamma[0], gamma[1], e_mod[sel], angle[sel],
                             ia, *shape_args)
            for col, value in zip(cols, values):
                col[sel] = value
    return kappa, cols


# @sc [decision:spin2_convention,decision:galaxies_and_survey.shear_composition]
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
    spin2: Spin2Convention | str = Spin2Convention.IAU,
    lmax: int | None = None,
    epsilon: float | None = None,
    nthreads: int = 1,
    block_size: int | None = None,
    intrinsic_shear: tuple[ArrayLike, ArrayLike] | None = None,
    device: str = "auto",
) -> PaintedCatalog:
    """Paint off-grid lensing shear onto real galaxy positions and ellipticity moduli.

    Pure function with explicit PRNG `key` (or explicit `rotation_angle`) and no
    hidden RNG. Differentiable with respect to `kappa_alm`, `shear_alm`, `e_mod`,
    `rotation_angle` and `intrinsic_shear`.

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
        Explicit JAX PRNG key for uniform spin-2 rotation of `e_mod`. The
        orientations depend on `key` and `N` only, not on `block_size` or `device`.
    rotation_angle
        Explicit spin-2 rotation angles in radians (`[0, 2*pi)`), mutually
        exclusive with `key`.
    reduced_shear
        If `True` (default), compute `g = gamma / (1 - kappa)`; if `False`, use
        `g = gamma`.
    composition
        `"seitz_schneider"` (default) or `"linear"` (`compose_ellipticity`).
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
        Number of galaxies painted at once on the CPU, to bound the memory of a
        large catalogue: the Legendre transform still runs once per tomographic
        bin, and only the interpolation to the galaxies streams over the blocks.
        By default a whole bin is painted at once, which is fastest. Changes the
        result only within `epsilon`. Ignored on the GPU and under a JAX transformation.
    intrinsic_shear
        Optional per-galaxy intrinsic-alignment shear `(gamma1_I, gamma2_I)` in
        the HEALPix convention (`alignments.intrinsic_shear_at`), added to the
        rotated shape noise before the lensing shear is composed with it.
    device
        `"auto"` (default), `"cpu"` or `"gpu"`. The GPU paints single-precision
        fields at `epsilon >= 1e-5`; everything else runs on the CPU.
    """
    spin2 = Spin2Convention.parse(spin2)
    _check_composition(composition)
    if (key is None) == (rotation_angle is None):
        raise ValueError("Provide exactly one of `key` or `rotation_angle`")
    if block_size is not None and block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    kap, shear, nbins, lmax = _normalize_alms(kappa_alm, shear_alm, lmax, reduced_shear)
    n_pts = int(np.shape(ra)[0])
    columns = {"dec": dec, "e_mod": e_mod, "weight": weight, "rotation_angle": rotation_angle, "tomo_bin": tomo_bin}
    for name, value in columns.items():
        if value is not None and np.shape(value) != (n_pts,):
            raise ValueError(f"{name} has shape {np.shape(value)}; expected {(n_pts,)}, as ra")
    rows = _rows_per_bin(tomo_bin, nbins)

    rdtype = sht._real_dtype(shear.dtype)
    if rotation_angle is None:
        rotation_angle = jax.random.uniform(key, (n_pts,), dtype=rdtype, maxval=2.0 * math.pi)
    shape_args = (reduced_shear, composition, _spin2_sign(spin2))
    traced = any(
        isinstance(x, jax.core.Tracer)
        for x in jax.tree.leaves((ra, dec, e_mod, weight, kap, shear, rotation_angle, intrinsic_shear))
    )
    double = rdtype != jnp.float32 or (epsilon is not None and float(epsilon) < 1e-5)
    unsupported = "positions in double precision (or with epsilon below 1e-5)" if double else ""
    on_gpu = n_pts > 0 and _gpu_sht.resolve_device(
        device, *jax.tree.leaves((ra, dec, e_mod, weight, kap, shear, rotation_angle, intrinsic_shear)),
        unsupported=unsupported,
    ) == "gpu"
    xp = jnp if traced or on_gpu else np
    pos = tuple(jnp.asarray(x) if traced else xp.asarray(x, dtype=np.float64) for x in (ra, dec))
    weight = xp.ones(n_pts, dtype=rdtype) if weight is None else xp.asarray(weight, dtype=rdtype)
    e_mod, angle = xp.asarray(e_mod, dtype=rdtype), xp.asarray(rotation_angle, dtype=rdtype)
    intrinsic = None if intrinsic_shear is None else tuple(xp.asarray(g, dtype=rdtype) for g in intrinsic_shear)

    if traced:
        kappa, cols = _paint_traced(kap, shear, *pos, e_mod, angle, intrinsic, rows, lmax, epsilon, nthreads, shape_args)
    elif on_gpu:
        kappa, cols = _paint_gpu(kap, shear, *pos, e_mod, angle, intrinsic, rows, lmax, shape_args)
    else:
        cdtype = np.result_type(np.dtype(rdtype), np.complex64)
        kappa, cols = _paint_cpu(
            None if kap is None else np.asarray(kap, dtype=cdtype), np.asarray(shear, dtype=cdtype), *pos, e_mod, angle,
            intrinsic, rows, lmax, sht._default_epsilon(rdtype, epsilon), int(nthreads), block_size, shape_args,
        )
    return PaintedCatalog(
        ra=ra, dec=dec, weight=weight, kappa_true=kappa, tomo_bin=tomo_bin,
        spin2=spin2, composition=composition, reduced_shear=reduced_shear, **dict(zip(_COLUMNS, cols)),
    )


def _rows_per_bin(tomo_bin: ArrayLike | None, nbins: int) -> list[np.ndarray] | None:
    """Indices of the galaxies of each bin, or `None` for a single bin without `tomo_bin`."""
    if tomo_bin is None:
        if nbins > 1:
            raise ValueError("`tomo_bin` is required when painting multiple source bins")
        return None
    if isinstance(tomo_bin, jax.core.Tracer):
        raise ValueError("tomo_bin must be a concrete array")
    bins = np.asarray(tomo_bin, dtype=np.int64)
    if bins.size and (bins.min() < 0 or bins.max() >= nbins):
        raise ValueError(f"tomo_bin entries must lie in [0, {nbins - 1}]")
    return [np.flatnonzero(bins == b) for b in range(nbins)]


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

    inj1 = per_galaxy(additive[0], tomo_bin, n_pts, dtype)
    inj2 = per_galaxy(additive[1], tomo_bin, n_pts, dtype)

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
        c_vec = per_galaxy(coeff, tomo_bin, n_pts, dtype)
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
    value: ArrayLike, tomo_bin: ArrayLike | None, n_gal: int, dtype
) -> Float[Array, "n_gal"]:
    """Broadcast a scalar, per-bin `(n_bins,)`, or per-galaxy `(n_gal,)` value to `(n_gal,)`.

    An array of length `n_gal` is per galaxy, whatever `tomo_bin` holds.
    """
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_gal,))
    if arr.shape == (n_gal,):
        return arr
    if arr.ndim != 1 or tomo_bin is None:
        raise ValueError(f"shape {arr.shape} is neither scalar nor ({n_gal},); a per-bin value needs `tomo_bin`")
    return arr[jnp.asarray(tomo_bin, dtype=jnp.int32)]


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
    spin2: Spin2Convention | str = Spin2Convention.IAU,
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
