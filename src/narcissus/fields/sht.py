"""Differentiable spherical harmonic transforms on HEALPix maps, Gauss-Legendre grids and arbitrary points.

Every transform is a JAX function backed by `ducc0` through `jaxbind`, with its exact
adjoint registered as the derivative, so it works under `jax.jit`, `jax.grad` and
`jax.vmap` in `float64`/`complex128` and `float32`/`complex64`. Spin 0 and spin 2.

- Full-sky HEALPix (RING): `alm2map`, `map2alm` and their adjoints; pixel weights from
  `load_pixel_weights`.
- Iso-latitude ring subsets of HEALPix (partial sky): `healpix_ring_subset`, `alm2map_rings`.
- Gauss-Legendre grids, where analysis is exact in one pass: `gl_shape`, `alm2map_gl`,
  `map2alm_gl` and their adjoints.
- Arbitrary positions (galaxies): `synthesis_points`, `adjoint_synthesis_points`, and the
  two-step `prepare_synthesis_points` / `eval_prepared_points`.
- Harmonic-space helpers: `almxfl`, `cosine_taper`, `alm2cl`, `alm_inner_product`, and the
  isometric real packing `complex_alm_to_real` / `real_to_complex_alm`.

All `alm` use HEALPix m-major triangular packing (`m = 0..lmax`, `l = m..lmax`) with the
`m = 0` modes real; spin-2 `alm` are `[E, B]` and spin-2 maps `[Q, U]` (`[gamma1, gamma2]`)
in the HEALPix sign convention.

HEALPix quadrature
------------------
HEALPix pixel centres do not form an exact quadrature grid, so `Y^T W Y != I`, where `Y`
is `alm2map`, `Y^T` is `adjoint_alm2map` and `W` the diagonal quadrature weights (uniform
pixel area `4 pi / npix`, or ring or pixel weights). `map2alm` evaluates `niter` steps of
Richardson iteration,

    a_0 = Y^T (W m),    a_k = a_{k-1} + Y^T (W (m - Y a_{k-1})),

and JAX differentiates the operator actually evaluated, at `niter + 1` syntheses and
`niter` adjoint syntheses per reverse pass. On a Gauss-Legendre grid (`ntheta >= lmax + 1`,
`nphi >= 2 lmax + 1`) `map2alm_gl` is exact in one pass, and so is its derivative.
"""

from __future__ import annotations

from functools import lru_cache, partial
import math
import os
from pathlib import Path
import pickle
import threading

import ducc0
import jax
from jax._src import ffi as _jax_ffi
from jax.interpreters import mlir as _mlir
import jax.numpy as jnp
from jaxbind import get_linear_call, load_kwargs
import jaxbind.jaxbind as _jb
from jaxtyping import ArrayLike
import numpy as np

from . import _gpu_sht

__all__ = [
    "alm2map",
    "map2alm",
    "adjoint_alm2map",
    "adjoint_map2alm",
    "load_pixel_weights",
    "has_pixel_weights",
    "expand_pixel_weights",
    "expand_ring_weights",
    "gl_shape",
    "gl_weights",
    "alm2map_gl",
    "map2alm_gl",
    "adjoint_alm2map_gl",
    "adjoint_map2alm_gl",
    "healpix_ring_subset",
    "alm2map_rings",
    "adjoint_alm2map_rings",
    "synthesis_points",
    "adjoint_synthesis_points",
    "prepare_synthesis_points",
    "eval_prepared_points",
    "almxfl",
    "cosine_taper",
    "alm2cl",
    "alm_bandpowers",
    "pseudo_cl_bandpowers",
    "alm_inner_product",
    "complex_alm_to_real",
    "real_to_complex_alm",
    "nalm",
    "alm_ell_m",
    "alm_size_to_lmax",
    "nside2npix",
    "npix2nside",
]


def _enable_jaxbind_ffi_effect() -> None:
    """Mark jaxbind FFI calls side-effecting so JAX's atexit barrier drains them.

    JAX executes pure FFI calls without runtime tokens, so `wait_for_tokens` at
    shutdown does not wait for queued `cpu_pycall` callbacks. An XLA worker
    thread calling `PyGILState_Ensure` after `Py_FinalizeEx` begins triggers
    `PyThread_exit_thread` -> `pthread_exit` -> `_Unwind_ForcedUnwind` across a
    `noexcept` frame, aborting with `terminate called without an active exception`.
    """

    def _exec_abstract_eff(*args, _func, **kwargs):
        return _jb._exec_abstract(*args, _func=_func, **kwargs), {_jax_ffi._FfiEffect}

    def _ffi_func_se(*args, _func, _platform="cpu", **kwargs):
        out_type = _jb._exec_abstract(*args, _func=_func, **kwargs)
        if _func.can_batch:
            assert "batch_axes" not in kwargs
            kwargs["batch_axes"] = _func.batch_axes
        kwargs_serial = np.frombuffer(pickle.dumps(kwargs), dtype=np.uint8)
        return jax.ffi.ffi_call(_platform + "_pycall", out_type, has_side_effect=True)(
            kwargs_serial, *args, id_func=id(_func.f)
        )

    _jb._prim.def_effectful_abstract_eval(_exec_abstract_eff)
    lowering = _mlir.lower_fun(_ffi_func_se, multiple_results=True)
    for platform in ("cpu", "gpu"):
        _mlir.register_lowering(_jb._prim, partial(lowering, _platform=platform), platform=platform)


_enable_jaxbind_ffi_effect()


def expand_ring_weights(nside: int, ring_weights: np.ndarray) -> np.ndarray:
    """Expand HEALPix `2 * nside` northern ring weights into full `(npix,)` quadrature weights."""
    ring_weights = np.asarray(ring_weights, dtype=np.float64).ravel()
    if ring_weights.shape[0] != 2 * nside:
        raise ValueError(f"Expected {2 * nside} ring weights, got {ring_weights.shape[0]}")
    npix = nside2npix(nside)
    om = 4.0 * math.pi / npix
    hpx = _hpx_sht_info(nside)
    nrings = len(hpx["ringstart"])
    out = np.empty(npix, dtype=np.float64)
    for r in range(nrings):
        idx = min(r, nrings - 1 - r)
        s, nphi = int(hpx["ringstart"][r]), int(hpx["nphi"][r])
        out[s : s + nphi] = om * (1.0 + ring_weights[idx])
    return out


def expand_pixel_weights(nside: int, compressed_weights: np.ndarray) -> np.ndarray:
    """Expand HEALPix 1/8th-octant compressed pixel weights into full `(npix,)` quadrature weights."""
    pw_comp = np.asarray(compressed_weights, dtype=np.float64).ravel()
    npix = nside2npix(nside)
    om = 4.0 * math.pi / npix
    hpx = _hpx_sht_info(nside)
    nrings = len(hpx["ringstart"])
    out = np.empty(npix, dtype=np.float64)
    pos = 0
    for r in range(2 * nside):
        nphi = int(hpx["nphi"][r])
        shifted = float(hpx["phi0"][r]) > 1e-12
        q = nphi // 4
        n_u = (q + 1) // 2 if shifted else (q // 2 + 1)
        vals = pw_comp[pos : pos + n_u]
        pos += n_u
        k = np.arange(q)
        idx = np.minimum(k, (q - 1 - k) if shifted else (q - k))
        ring_vals = np.tile(vals[idx], 4)
        s_n = int(hpx["ringstart"][r])
        out[s_n : s_n + nphi] = om * (1.0 + ring_vals)
        r_s = nrings - 1 - r
        if r_s != r:
            s_s = int(hpx["ringstart"][r_s])
            out[s_s : s_s + nphi] = om * (1.0 + ring_vals)
    if pos != pw_comp.shape[0]:
        raise ValueError(f"Compressed weight length {pw_comp.shape[0]} != expected {pos}")
    return out


def _find_pixel_weights_file(nside: int, datapath: str | os.PathLike | None = None) -> Path | None:
    """Locate `healpix_full_weights_nside_{nside:04d}.fits` without importing astropy/healpy."""
    fname = f"healpix_full_weights_nside_{nside:04d}.fits"
    candidates: list[Path] = []
    if datapath is not None:
        candidates.append(Path(datapath))
    env_dp = os.environ.get("HEALPY_DATAPATH")
    if env_dp:
        candidates.append(Path(env_dp))
    candidates.append(Path(__file__).resolve().parents[3] / ".healpy_data")
    candidates.append(Path.home() / ".healpy")
    for base in candidates:
        for rel in (Path("full_weights") / fname, Path(fname)):
            p = base / rel
            if p.is_file():
                return p
    # Fallback: astropy URL download cache populated by healpy >= 1.16 (~/.astropy/cache/download/url)
    astropy_cache = Path.home() / ".astropy" / "cache" / "download" / "url"
    if astropy_cache.is_dir():
        for entry in astropy_cache.iterdir():
            url_file = entry / "url"
            contents = entry / "contents"
            if url_file.is_file() and contents.is_file():
                try:
                    if url_file.read_text(encoding="utf-8", errors="ignore").strip().endswith(fname):
                        return contents
                except OSError:
                    continue
    return None


def _read_fits_1d_f64_bintable(path: Path) -> np.ndarray:
    """Read a 1-column float64 FITS BINTABLE extension with pure NumPy (no astropy)."""
    with open(path, "rb") as fh:
        # Advance past primary HDU header (NAXIS=0)
        while True:
            blk = fh.read(2880)
            if len(blk) < 2880:
                raise ValueError(f"Truncated primary FITS header in {path}")
            if any(blk[i : i + 8] == b"END     " for i in range(0, 2880, 80)):
                break

        # Parse extension HDU header for NAXIS1, NAXIS2, TFORM1
        naxis1 = None
        naxis2 = None
        tform1 = None
        while True:
            blk = fh.read(2880)
            if len(blk) < 2880:
                raise ValueError(f"Truncated extension FITS header in {path}")
            found_end = False
            for i in range(0, 2880, 80):
                card = blk[i : i + 80].decode("ascii", errors="replace")
                key = card[:8].strip()
                if key == "END":
                    found_end = True
                    break
                if key == "NAXIS1":
                    naxis1 = int(card.split("=", 1)[1].split("/", 1)[0].strip())
                elif key == "NAXIS2":
                    naxis2 = int(card.split("=", 1)[1].split("/", 1)[0].strip())
                elif key == "TFORM1":
                    tform1 = card.split("=", 1)[1].split("/", 1)[0].strip().strip("'").strip()
            if found_end:
                break

        if naxis1 != 8 or naxis2 is None or tform1 not in ("1D", "D"):
            raise ValueError(
                f"Unsupported FITS pixel-weights layout in {path}: "
                f"NAXIS1={naxis1}, NAXIS2={naxis2}, TFORM1={tform1!r}"
            )
        raw = fh.read(8 * naxis2)
        if len(raw) != 8 * naxis2:
            raise ValueError(f"Truncated FITS data in {path}")
    return np.frombuffer(raw, dtype=">f8", count=naxis2).astype(np.float64, copy=True)


def has_pixel_weights(nside: int, datapath: str | os.PathLike | None = None) -> bool:
    """Return True if a HEALPix full pixel-weights FITS file is available locally for `nside`."""
    return _find_pixel_weights_file(nside, datapath=datapath) is not None


@lru_cache(maxsize=2)
def _load_pixel_weights_cached(nside: int, path_str: str) -> np.ndarray:
    pw_comp = _read_fits_1d_f64_bintable(Path(path_str))
    out = expand_pixel_weights(nside, pw_comp)
    out.setflags(write=False)
    return out


def load_pixel_weights(nside: int, datapath: str | os.PathLike | None = None) -> np.ndarray:
    """Load and expand HEALPix full pixel weights for `nside` into a `(npix,)` float64 array.

    Searches `datapath`, `HEALPY_DATAPATH`, `<repo>/.healpy_data`, and `~/.healpy`
    without requiring `healpy` or `astropy` at runtime.
    """
    path = _find_pixel_weights_file(nside, datapath=datapath)
    if path is None:
        raise FileNotFoundError(
            f"HEALPix pixel weights for nside={nside} not found "
            f"(checked datapath={datapath!r}, HEALPY_DATAPATH={os.environ.get('HEALPY_DATAPATH')!r})"
        )
    return _load_pixel_weights_cached(int(nside), str(path))


def nalm(lmax: int, mmax: int | None = None) -> int:
    """Return the number of complex spherical harmonic coefficients."""
    if mmax is None:
        mmax = lmax
    return ((mmax + 1) * (mmax + 2)) // 2 + (mmax + 1) * (lmax - mmax)


def npix2nside(npix: int) -> int:
    """Return HEALPix nside from number of pixels."""
    nside_sq, rem = divmod(npix, 12)
    nside = math.isqrt(nside_sq)
    if rem != 0 or nside * nside != nside_sq or (nside & (nside - 1)) != 0 or nside < 1:
        raise ValueError(f"Invalid HEALPix npix={npix}")
    return nside


def nside2npix(nside: int) -> int:
    """Return number of pixels for a HEALPix nside."""
    return 12 * nside * nside


def alm_size_to_lmax(size: int) -> int:
    """Infer triangular lmax (mmax == lmax) from complex alm length."""
    disc = 1 + 8 * size
    root = math.isqrt(disc)
    if root * root != disc or (root - 3) % 2 != 0:
        raise ValueError(f"alm length {size} does not match triangular (lmax+1)(lmax+2)/2")
    return (root - 3) // 2


@lru_cache(maxsize=64)
def alm_ell_m(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ell, m)` index arrays in HEALPix m-major ordering for `mmax == lmax`."""
    ells = []
    ms = []
    for m in range(lmax + 1):
        ls = np.arange(m, lmax + 1, dtype=np.int32)
        ells.append(ls)
        ms.append(np.full(ls.shape, m, dtype=np.int32))
    return np.concatenate(ells), np.concatenate(ms)


@lru_cache(maxsize=32)
def _hpx_sht_info(nside: int) -> dict[str, np.ndarray]:
    return ducc0.healpix.Healpix_Base(nside, "RING").sht_info()


def _real_dtype(dtype) -> jnp.dtype:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.complex64:
        return jnp.dtype(jnp.float32)
    if dtype == jnp.complex128:
        return jnp.dtype(jnp.float64)
    return dtype


def _complex_dtype(dtype) -> jnp.dtype:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return jnp.dtype(jnp.complex64)
    if dtype == jnp.float64:
        return jnp.dtype(jnp.complex128)
    return dtype


# @sc [decision:lightcone_engine.sht_grid_mode,label:adjoint] sht-complex-real-inner-product
# m > 0 modes carry sqrt(2) / 1/sqrt(2) scaling (and 2*conj / 0.5*conj on SHT transposes) so JAX VJPs preserve the real SH inner product.
def complex_alm_to_real(alm: jax.Array, lmax: int) -> jax.Array:
    """Pack complex HEALPix `alm` into the isometric real vector expected by jaxbind.

    For `m = 0`, keeps `Re(alm)`. For `m > 0`, scales `(Re(alm), Im(alm))` by
    `sqrt(2)` and interleaves them so the Euclidean dot product on the packed
    real vector equals the spherical-harmonic inner product
    `sum_{l} a_{l0} b_{l0} + 2 sum_{m>0, l} Re(a_{lm}^* b_{lm})`.
    """
    rdtype = _real_dtype(alm.dtype)
    sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=rdtype)
    m0 = jnp.real(alm[..., : lmax + 1]).astype(rdtype)
    mp = alm[..., lmax + 1 :]
    re = jnp.real(mp).astype(rdtype) * sqrt2
    im = jnp.imag(mp).astype(rdtype) * sqrt2
    mp_real = jnp.stack([re, im], axis=-1).reshape(alm.shape[:-1] + (-1,))
    return jnp.concatenate([m0, mp_real], axis=-1)


def real_to_complex_alm(realalm: jax.Array, lmax: int) -> jax.Array:
    """Unpack the isometric real vector back to complex HEALPix `alm`."""
    rdtype = _real_dtype(realalm.dtype)
    inv_sqrt2 = jnp.asarray(math.sqrt(0.5), dtype=rdtype)
    m0 = realalm[..., : lmax + 1]
    mp = realalm[..., lmax + 1 :].reshape(realalm.shape[:-1] + (-1, 2))
    m0_c = jax.lax.complex(m0, jnp.zeros_like(m0))
    mp_c = jax.lax.complex(mp[..., 0] * inv_sqrt2, mp[..., 1] * inv_sqrt2)
    return jnp.concatenate([m0_c, mp_c], axis=-1)


def alm_inner_product(a: jax.Array, b: jax.Array, lmax: int | None = None) -> jax.Array:
    """Real spherical-harmonic inner product `sum_{m=0} Re(a* b) + 2 sum_{m>0} Re(a* b)`."""
    if lmax is None:
        lmax = alm_size_to_lmax(a.shape[-1])
    m0 = jnp.sum(jnp.real(jnp.conj(a[..., : lmax + 1]) * b[..., : lmax + 1]))
    mp = jnp.sum(jnp.real(jnp.conj(a[..., lmax + 1 :]) * b[..., lmax + 1 :]))
    return m0 + jnp.asarray(2.0, dtype=m0.dtype) * mp


def almxfl(alm: ArrayLike, fl: ArrayLike, lmax: int | None = None) -> jax.Array:
    """Multiply HEALPix `alm` by an `ell`-dependent filter `fl`, preserving `alm.dtype`."""
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    ell, _ = alm_ell_m(lmax)
    rdtype = _real_dtype(alm.dtype)
    fl = jnp.asarray(fl, dtype=rdtype)
    if fl.shape[0] <= lmax:
        fl = jnp.pad(fl, (0, lmax + 1 - fl.shape[0]))
    return alm * fl[ell]


def cosine_taper(
    alm: ArrayLike,
    l_min: int,
    l_cut: int | float | ArrayLike,
    l_width: int | float | ArrayLike,
    *,
    lmax: int | None = None,
) -> jax.Array:
    """Apply a ringing-free cosine-tapered harmonic scale cut to HEALPix `alm`.

    Multiplies `alm` by the smooth raised-cosine window `w_ell` (`jax-fli` Eq. 12):

        w_ell = 0                                                   for ell < l_min or ell >= l_cut
        w_ell = 1                                                   for l_min <= ell <= l_cut - l_width
        w_ell = 0.5 * (1 + cos(pi * (ell - (l_cut - l_width)) / l_width))
                                                                    for l_cut - l_width < ell < l_cut

    When `l_width == 0`, reduces to the hard top-hat `l_min <= ell <= l_cut`.
    Preserves `alm.dtype` and arbitrary leading batch dimensions, and is
    differentiable with respect to `alm` (and `l_cut`, `l_width` for `l_width > 0`).
    """
    if not isinstance(l_width, jax.core.Tracer) and float(l_width) < 0.0:
        raise ValueError(f"l_width must be non-negative, got {l_width}")
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    rdtype = _real_dtype(alm.dtype)
    ell = jnp.arange(lmax + 1, dtype=rdtype)
    l_cut_j = jnp.asarray(l_cut, dtype=rdtype)
    l_width_j = jnp.asarray(l_width, dtype=rdtype)
    l_start = l_cut_j - l_width_j

    has_taper = l_width_j > 0.0
    safe_width = jnp.where(has_taper, l_width_j, jnp.asarray(1.0, dtype=rdtype))
    t = jnp.clip((ell - l_start) / safe_width, 0.0, 1.0)
    taper = jnp.asarray(0.5, dtype=rdtype) * (
        jnp.asarray(1.0, dtype=rdtype) + jnp.cos(jnp.asarray(math.pi, dtype=rdtype) * t)
    )
    hard = jnp.where(
        ell <= l_cut_j, jnp.asarray(1.0, dtype=rdtype), jnp.asarray(0.0, dtype=rdtype)
    )
    w_hi = jnp.where(has_taper, taper, hard)
    fl = jnp.where(ell >= jnp.asarray(l_min, dtype=rdtype), w_hi, jnp.asarray(0.0, dtype=rdtype))
    return almxfl(alm, fl, lmax=lmax)


def alm2cl(
    alm1: jax.Array,
    alm2: jax.Array | None = None,
    lmax: int | None = None,
) -> jax.Array:
    """Compute angular power spectrum `C_ell` from HEALPix `alm` array(s)."""
    alm1 = jnp.asarray(alm1)
    if alm2 is None:
        alm2 = alm1
    else:
        alm2 = jnp.asarray(alm2)
    if lmax is None:
        lmax = alm_size_to_lmax(alm1.shape[-1])
    ell, m = alm_ell_m(lmax)
    rdtype = _real_dtype(jnp.result_type(alm1.dtype, alm2.dtype))
    weights = jnp.where(
        jnp.asarray(m) == 0,
        jnp.asarray(1.0, dtype=rdtype),
        jnp.asarray(2.0, dtype=rdtype),
    )
    prod = jnp.real(jnp.conj(alm1) * alm2).astype(rdtype) * weights
    ell_idx = jnp.asarray(ell)
    denom = jnp.asarray(2.0, dtype=rdtype) * jnp.arange(lmax + 1, dtype=rdtype) + jnp.asarray(
        1.0, dtype=rdtype
    )
    if prod.ndim == 1:
        return jax.ops.segment_sum(prod, ell_idx, num_segments=lmax + 1) / denom
    flat = prod.reshape((-1, prod.shape[-1]))
    sums = jax.vmap(lambda x: jax.ops.segment_sum(x, ell_idx, num_segments=lmax + 1))(flat)
    return sums.reshape(prod.shape[:-1] + (lmax + 1,)) / denom


def _tophat_bandpower_windows(ell_edges: ArrayLike, lmax: int) -> np.ndarray:
    ell = np.arange(int(lmax) + 1)
    edges = np.asarray(ell_edges)
    inside = (ell[None, :] >= edges[:-1, None]) & (ell[None, :] < edges[1:, None])
    return inside / inside.sum(axis=1, keepdims=True)


def alm_bandpowers(
    alms: ArrayLike,
    ell_edges: ArrayLike,
    lmax: int | None = None,
) -> jax.Array:
    """Compute top-hat pseudo-`C_ell` bandpowers from 1D `(nalm,)` or stacked `(n_bins, nalm)` alms.

    For a single `alm` returns `(n_bands,)`. For `(n_bins, nalm)` returns all
    upper-triangular auto- and cross-bandpowers `(n_bins * (n_bins + 1) // 2, n_bands)`.
    """
    a = jnp.asarray(alms)
    if lmax is None:
        lmax = alm_size_to_lmax(a.shape[-1])
    rdtype = _real_dtype(a.dtype)
    win = jnp.asarray(_tophat_bandpower_windows(ell_edges, lmax), dtype=rdtype)
    if a.ndim == 1:
        return win @ alm2cl(a, lmax=lmax)
    n_bins = a.shape[0]
    pairs = [win @ alm2cl(a[i], a[j], lmax=lmax) for i in range(n_bins) for j in range(i, n_bins)]
    return jnp.stack(pairs, axis=0)


def pseudo_cl_bandpowers(
    maps: ArrayLike,
    ell_edges: ArrayLike,
    lmax: int,
    *,
    spin: int = 0,
    niter: int = 0,
    weights: ArrayLike | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Compute spin-0 or spin-2 E-mode pseudo-`C_ell` bandpowers from HEALPix map(s).

    - `spin=0`: `(npix,)` -> `(n_bands,)`; `(n_bins, npix)` -> `(n_pairs, n_bands)`.
    - `spin=2`: `(2, npix)` -> `(n_bands,)`; `(n_bins, 2, npix)` -> `(n_pairs, n_bands)`.
    """
    m = jnp.asarray(maps)
    if spin == 0:
        if m.ndim == 1:
            alms = map2alm(m, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads)
        else:
            alms = jnp.stack(
                [map2alm(m[b], lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads) for b in range(m.shape[0])],
                axis=0,
            )
    elif spin == 2:
        if m.ndim == 2:
            alms = map2alm(m, lmax, spin=2, niter=niter, weights=weights, nthreads=nthreads)[0]
        else:
            alms = jnp.stack(
                [map2alm(m[b], lmax, spin=2, niter=niter, weights=weights, nthreads=nthreads)[0] for b in range(m.shape[0])],
                axis=0,
            )
    else:
        raise ValueError(f"pseudo_cl_bandpowers supports spin 0 or 2, got spin={spin}")
    return alm_bandpowers(alms, ell_edges, lmax=lmax)


def _check_spin(spin: int) -> int:
    if spin not in (0, 1, 2, 3):
        raise ValueError(f"Only spin 0, 1, 2, and 3 are supported, got spin={spin}")
    return 1 if spin == 0 else 2


def _scale_and_conj_2_inplace(alm: np.ndarray, lmax: int) -> None:
    """In-place JAX complex transpose scaling: m=0 -> Re(alm), m>0 -> 2 * conj(alm)."""
    alm[:, : lmax + 1].imag = 0.0
    mp = alm[:, lmax + 1 :]
    np.conjugate(mp, out=mp)
    mp *= alm.real.dtype.type(2.0)


def _scale_and_conj_half(alm: np.ndarray, lmax: int) -> np.ndarray:
    """Return copy with m=0 -> Re(alm), m>0 -> 0.5 * conj(alm) for JAX complex transpose."""
    out = np.empty_like(alm)
    out[:, : lmax + 1] = alm[:, : lmax + 1].real
    mp = out[:, lmax + 1 :]
    np.conjugate(alm[:, lmax + 1 :], out=mp)
    mp *= alm.real.dtype.type(0.5)
    return out


# ---------------------------------------------------------------------------
# Full-sky HEALPix RING SHT primitives (zero-copy complex alm via jaxbind)
# ---------------------------------------------------------------------------


def _hpx_syn_impl(out, args, kwargs_dump):
    (alm,) = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    hpx = _hpx_sht_info(kw["nside"])
    ducc0.sht.synthesis(
        alm=alm,
        map=out[0],
        theta=hpx["theta"],
        phi0=hpx["phi0"],
        nphi=hpx["nphi"],
        ringstart=hpx["ringstart"],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _hpx_syn_T_impl(out, args, kwargs_dump):
    (maps,) = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    hpx = _hpx_sht_info(kw["nside"])
    ducc0.sht.adjoint_synthesis(
        map=maps,
        alm=out[0],
        theta=hpx["theta"],
        phi0=hpx["phi0"],
        nphi=hpx["nphi"],
        ringstart=hpx["ringstart"],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )
    _scale_and_conj_2_inplace(out[0], lmax)


def _hpx_adj_impl(out, args, kwargs_dump):
    (maps,) = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    hpx = _hpx_sht_info(kw["nside"])
    ducc0.sht.adjoint_synthesis(
        map=maps,
        alm=out[0],
        theta=hpx["theta"],
        phi0=hpx["phi0"],
        nphi=hpx["nphi"],
        ringstart=hpx["ringstart"],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _hpx_adj_T_impl(out, args, kwargs_dump):
    (alm,) = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    hpx = _hpx_sht_info(kw["nside"])
    alm_in = _scale_and_conj_half(alm, lmax)
    ducc0.sht.synthesis(
        alm=alm_in,
        map=out[0],
        theta=hpx["theta"],
        phi0=hpx["phi0"],
        nphi=hpx["nphi"],
        ringstart=hpx["ringstart"],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _hpx_syn_abstract(*args, **kwargs):
    (alm,) = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    return (((ncomp, nside2npix(kwargs["nside"])), _real_dtype(alm.dtype)),)


def _hpx_adj_abstract(*args, **kwargs):
    (maps,) = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    lmax = kwargs["lmax"]
    return (((ncomp, nalm(lmax)), _complex_dtype(maps.dtype)),)


_hpx_syn_prim = get_linear_call(_hpx_syn_impl, _hpx_syn_T_impl, _hpx_syn_abstract, _hpx_adj_abstract)
_hpx_adj_prim = get_linear_call(_hpx_adj_impl, _hpx_adj_T_impl, _hpx_adj_abstract, _hpx_syn_abstract)


def alm2map(
    alm: jax.Array,
    nside: int,
    lmax: int | None = None,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize HEALPix RING map(s) from complex spherical harmonic coefficients.

    For `spin=0`, `alm` has shape `(nalm,)` and output has shape `(npix,)`.
    For `spin=2`, `alm` has shape `(2, nalm)` (`[E, B]`) and output has shape
    `(2, npix)` (`[Q, U]` / `[gamma1, gamma2]` in HEALPix convention).
    """
    ncomp = _check_spin(spin)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    alm_2d = alm_2d.astype(_complex_dtype(alm_2d.dtype))
    (maps,) = _hpx_syn_prim(
        alm_2d, nside=int(nside), lmax=int(lmax), spin=int(spin), nthreads=int(nthreads)
    )
    return maps[0] if squeeze else maps


def adjoint_alm2map(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Exact spherical-harmonic adjoint of `alm2map` (`ducc0.sht.adjoint_synthesis`).

    Satisfies `<alm2map(a), m>_pix == <a, adjoint_alm2map(m)>_alm` to machine precision.
    For `spin=0`, `maps` has shape `(npix,)` and output has shape `(nalm,)`.
    For `spin=2`, `maps` has shape `(2, npix)` and output has shape `(2, nalm)`.
    """
    ncomp = _check_spin(spin)
    maps = jnp.asarray(maps)
    squeeze = spin == 0 and maps.ndim == 1
    maps_2d = maps[None, :] if squeeze else maps
    nside = npix2nside(maps_2d.shape[-1])
    if maps_2d.shape != (ncomp, nside2npix(nside)):
        raise ValueError(
            f"Expected map shape {(ncomp, nside2npix(nside))}, got {maps_2d.shape}"
        )

    (alm,) = _hpx_adj_prim(
        maps_2d, nside=int(nside), lmax=int(lmax), spin=int(spin), nthreads=int(nthreads)
    )
    return alm[0] if squeeze else alm


def _resolve_weights(npix: int, dtype, weights: jax.Array | None) -> jax.Array:
    if weights is None:
        return jnp.asarray(4.0 * math.pi / npix, dtype=dtype)
    return jnp.asarray(weights, dtype=dtype)


# @sc [decision:lightcone_engine.sht_grid_mode]
def map2alm(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Analyze HEALPix RING map(s) into complex spherical harmonic coefficients.

    Uses `niter` Richardson iterations with quadrature weights `weights`
    (uniform `4*pi / npix` when `weights is None`). Matches `healpy.map2alm`
    for identical weights and iteration count.
    """
    _check_spin(spin)
    maps = jnp.asarray(maps)
    npix = maps.shape[-1]
    nside = npix2nside(npix)
    w = _resolve_weights(npix, maps.dtype, weights)

    alm = adjoint_alm2map(maps * w, lmax, spin=spin, nthreads=nthreads)
    for _ in range(niter):
        residual = maps - alm2map(alm, nside, lmax=lmax, spin=spin, nthreads=nthreads)
        alm = alm + adjoint_alm2map(residual * w, lmax, spin=spin, nthreads=nthreads)
    return alm


def adjoint_map2alm(
    alm: jax.Array,
    nside: int,
    lmax: int | None = None,
    *,
    spin: int = 0,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Exact adjoint of `map2alm` with respect to `<., .>_alm` and `<., .>_pix`.

    Satisfies `<map2alm(m), a>_alm == <m, adjoint_map2alm(a)>_pix` to machine precision.
    """
    _check_spin(spin)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    npix = nside2npix(nside)
    rdtype = _real_dtype(alm.dtype)
    w = _resolve_weights(npix, rdtype, weights)

    # M_k = sum_{j=0}^{niter} R^j Y^T W  =>  M_k^T = W Y sum_{j=0}^{niter} R^j
    # where R = I - Y^T W Y is self-adjoint under <., .>_alm.
    r = alm
    acc = alm
    for _ in range(niter):
        proj = alm2map(r, nside, lmax=lmax, spin=spin, nthreads=nthreads)
        r = r - adjoint_alm2map(proj * w, lmax, spin=spin, nthreads=nthreads)
        acc = acc + r
    return alm2map(acc, nside, lmax=lmax, spin=spin, nthreads=nthreads) * w


# ---------------------------------------------------------------------------
# Arbitrary iso-latitude ring-subset SHTs (e.g. UNIONS / Euclid footprints)
# ---------------------------------------------------------------------------


def _rings_syn_impl(out, args, kwargs_dump):
    theta, phi0, nphi, ringstart, alm = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.synthesis(
        alm=alm,
        map=out[0],
        theta=np.ascontiguousarray(theta, dtype=np.float64),
        phi0=np.ascontiguousarray(phi0, dtype=np.float64),
        nphi=np.ascontiguousarray(nphi, dtype=np.uint64),
        ringstart=np.ascontiguousarray(ringstart, dtype=np.uint64),
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _rings_syn_T_impl(out, args, kwargs_dump):
    theta, phi0, nphi, ringstart, maps = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.adjoint_synthesis(
        map=maps,
        alm=out[0],
        theta=np.ascontiguousarray(theta, dtype=np.float64),
        phi0=np.ascontiguousarray(phi0, dtype=np.float64),
        nphi=np.ascontiguousarray(nphi, dtype=np.uint64),
        ringstart=np.ascontiguousarray(ringstart, dtype=np.uint64),
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )
    _scale_and_conj_2_inplace(out[0], lmax)


def _rings_adj_impl(out, args, kwargs_dump):
    theta, phi0, nphi, ringstart, maps = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.adjoint_synthesis(
        map=maps,
        alm=out[0],
        theta=np.ascontiguousarray(theta, dtype=np.float64),
        phi0=np.ascontiguousarray(phi0, dtype=np.float64),
        nphi=np.ascontiguousarray(nphi, dtype=np.uint64),
        ringstart=np.ascontiguousarray(ringstart, dtype=np.uint64),
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _rings_adj_T_impl(out, args, kwargs_dump):
    theta, phi0, nphi, ringstart, alm = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    alm_in = _scale_and_conj_half(alm, lmax)
    ducc0.sht.synthesis(
        alm=alm_in,
        map=out[0],
        theta=np.ascontiguousarray(theta, dtype=np.float64),
        phi0=np.ascontiguousarray(phi0, dtype=np.float64),
        nphi=np.ascontiguousarray(nphi, dtype=np.uint64),
        ringstart=np.ascontiguousarray(ringstart, dtype=np.uint64),
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        nthreads=kw["nthreads"],
    )


def _rings_syn_abstract(*args, **kwargs):
    _, _, _, _, alm = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    return (((ncomp, kwargs["npix"]), _real_dtype(alm.dtype)),)


def _rings_adj_abstract(*args, **kwargs):
    _, _, _, _, maps = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    lmax = kwargs["lmax"]
    return (((ncomp, nalm(lmax)), _complex_dtype(maps.dtype)),)


_rings_syn_prim = get_linear_call(
    _rings_syn_impl,
    _rings_syn_T_impl,
    _rings_syn_abstract,
    _rings_adj_abstract,
    first_n_args_fixed=4,
)
_rings_adj_prim = get_linear_call(
    _rings_adj_impl,
    _rings_adj_T_impl,
    _rings_adj_abstract,
    _rings_syn_abstract,
    first_n_args_fixed=4,
)


def healpix_ring_subset(
    nside: int,
    *,
    theta_min: float = 0.0,
    theta_max: float = math.pi,
    ring_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | int]:
    """Select a subset of HEALPix RING iso-latitude rings and build compact buffer indexing.

    Returns a dict with keys `theta`, `nphi`, `phi0`, `ringstart`, `npix`, and
    `pix_indices` (mapping compact buffer indices back to full-sky RING pixel indices).
    """
    hpx = _hpx_sht_info(nside)
    theta_all = hpx["theta"]
    if ring_mask is None:
        mask = (theta_all >= theta_min) & (theta_all <= theta_max)
    else:
        mask = np.asarray(ring_mask, dtype=bool)
        if mask.shape != theta_all.shape:
            raise ValueError(f"ring_mask shape {mask.shape} != nrings {theta_all.shape}")

    theta = np.ascontiguousarray(theta_all[mask], dtype=np.float64)
    nphi = np.ascontiguousarray(hpx["nphi"][mask], dtype=np.uint64)
    phi0 = np.ascontiguousarray(hpx["phi0"][mask], dtype=np.float64)
    ringstart = np.zeros_like(nphi)
    if nphi.size > 1:
        ringstart[1:] = np.cumsum(nphi[:-1], dtype=np.uint64)
    npix_sub = int(np.sum(nphi))

    orig_starts = hpx["ringstart"][mask]
    pix_indices = np.empty(npix_sub, dtype=np.int64)
    pos = 0
    for s_orig, n_p in zip(orig_starts, nphi, strict=True):
        s_i, n_i = int(s_orig), int(n_p)
        pix_indices[pos : pos + n_i] = np.arange(s_i, s_i + n_i, dtype=np.int64)
        pos += n_i

    return {
        "theta": theta,
        "nphi": nphi,
        "phi0": phi0,
        "ringstart": ringstart,
        "npix": npix_sub,
        "pix_indices": pix_indices,
    }


def _pack_ring_geom(
    theta: np.ndarray | jax.Array,
    nphi: np.ndarray | jax.Array,
    phi0: np.ndarray | jax.Array,
    ringstart: np.ndarray | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, int]:
    """Validate ring geometry and return JAX arrays plus concrete buffer size `npix`."""
    fdt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    idt = jnp.uint64 if jax.config.jax_enable_x64 else jnp.uint32
    nphi_np = np.asarray(nphi, dtype=np.uint64)
    rs_np = np.asarray(ringstart, dtype=np.uint64)
    npix = int(np.max(rs_np + nphi_np)) if nphi_np.size > 0 else 0
    return (
        jnp.asarray(theta, dtype=fdt),
        jnp.asarray(phi0, dtype=fdt),
        jnp.asarray(nphi_np, dtype=idt),
        jnp.asarray(rs_np, dtype=idt),
        npix,
    )


def alm2map_rings(
    alm: jax.Array,
    theta: np.ndarray | jax.Array,
    nphi: np.ndarray | jax.Array,
    phi0: np.ndarray | jax.Array,
    ringstart: np.ndarray | jax.Array,
    lmax: int | None = None,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize complex `alm` onto an arbitrary subset of iso-latitude rings with exact JVP/VJP."""
    ncomp = _check_spin(spin)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    th_j, ph_j, nphi_j, rs_j, npix = _pack_ring_geom(theta, nphi, phi0, ringstart)
    alm_2d = alm_2d.astype(_complex_dtype(alm_2d.dtype))
    (maps,) = _rings_syn_prim(
        th_j,
        ph_j,
        nphi_j,
        rs_j,
        alm_2d,
        lmax=int(lmax),
        spin=int(spin),
        npix=npix,
        nthreads=int(nthreads),
    )
    return maps[0] if squeeze else maps


def adjoint_alm2map_rings(
    maps: jax.Array,
    theta: np.ndarray | jax.Array,
    nphi: np.ndarray | jax.Array,
    phi0: np.ndarray | jax.Array,
    ringstart: np.ndarray | jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Exact spherical-harmonic adjoint of `alm2map_rings`."""
    ncomp = _check_spin(spin)
    maps = jnp.asarray(maps)
    squeeze = spin == 0 and maps.ndim == 1
    maps_2d = maps[None, :] if squeeze else maps
    th_j, ph_j, nphi_j, rs_j, npix = _pack_ring_geom(theta, nphi, phi0, ringstart)
    if maps_2d.shape != (ncomp, npix):
        raise ValueError(f"Expected map shape {(ncomp, npix)}, got {maps_2d.shape}")
    (alm,) = _rings_adj_prim(
        th_j,
        ph_j,
        nphi_j,
        rs_j,
        maps_2d,
        lmax=int(lmax),
        spin=int(spin),
        npix=npix,
        nthreads=int(nthreads),
    )
    return alm[0] if squeeze else alm


# ---------------------------------------------------------------------------
# Gauss-Legendre 2D grid SHTs (exact 1-pass analysis and exact JVP/VJP)
# ---------------------------------------------------------------------------


# @sc [decision:lightcone_engine.sht_grid_mode]
def gl_shape(lmax: int, oversample: float = 1.0) -> tuple[int, int]:
    """Return `(ntheta, nphi)` for a Gauss-Legendre grid supporting band limit `lmax`.

    `ntheta` is the smallest multiple of four at least `max(lmax + 1, ceil(oversample * lmax) + 1)`,
    and `nphi` the smallest even FFT-friendly length (`ducc0.fft.good_size`) at least
    `max(2 * lmax + 1, 2 * ntheta - 1)`. Quadrature stays exact; the rounding lets SHTns run
    the same grid (its GPU transforms need a multiple of four rings and an even `nphi`).
    """
    if oversample < 1.0:
        raise ValueError(f"oversample must be >= 1.0, got {oversample}")
    ntheta = max(int(lmax) + 1, math.ceil(oversample * lmax) + 1)
    ntheta = -(-ntheta // 4) * 4
    nphi = int(ducc0.fft.good_size(max(2 * int(lmax) + 1, 2 * ntheta - 1), True))
    while nphi % 2:
        nphi = int(ducc0.fft.good_size(nphi + 1, True))
    return int(ntheta), int(nphi)


@lru_cache(maxsize=64)
def gl_weights(ntheta: int, nphi: int) -> np.ndarray:
    """Return per-ring pixel solid angles `(ntheta,)` on a `(ntheta, nphi)` GL grid.

    Summing `gl_weights(ntheta, nphi)[:, None]` over all `(ntheta, nphi)` pixels
    equals `4 * pi`.
    """
    w = np.asarray(ducc0.sht.get_gridweights("GL", int(ntheta)), dtype=np.float64) / float(nphi)
    w.setflags(write=False)
    return w


def _check_gl_backend(spin: int, backend: str) -> tuple[int, str]:
    ncomp = _check_spin(spin)
    if backend not in ("ducc0", "shtns", "gpu", "auto"):
        raise ValueError(
            f"backend must be 'ducc0', 'shtns', 'gpu', or 'auto', got {backend!r}"
        )
    if backend == "shtns" and spin != 0:
        raise ValueError("the SHTns backend runs spin-0 transforms only")
    if backend == "gpu":
        if spin not in (0, 2):
            raise ValueError(f"the GPU GL backend runs spin-0 and spin-2 transforms only, got spin={spin}")
        if not _gpu_sht.gpu_available():
            raise RuntimeError("backend='gpu' requested, but no CUDA GPU with libnvrtc is available")
        return ncomp, "gpu"
    if backend == "auto":
        if spin in (0, 2) and _gpu_sht.gpu_available():
            return ncomp, "gpu"
        return ncomp, "ducc0"
    return ncomp, backend


@lru_cache(maxsize=8)
def _shtns_plan(lmax: int, ntheta: int, nphi: int):
    """An SHTns spin-0 plan on the `(ntheta, nphi)` Gauss grid (GPU when available), and its lock."""
    import shtns

    plan = shtns.sht(lmax, lmax, 1, shtns.sht_orthonormal, 0)
    plan.set_grid(
        ntheta, nphi, flags=shtns.sht_gauss | shtns.SHT_PHI_CONTIGUOUS | shtns.SHT_ALLOW_GPU, polar_opt=0
    )
    return plan, threading.Lock()


def _gl_synthesis(alm: np.ndarray, out: np.ndarray, kw: dict) -> None:
    """`out = Y alm` on the GL grid (`ducc0`, or SHTns for spin 0)."""
    if kw["backend"] == "shtns":
        plan, lock = _shtns_plan(kw["lmax"], kw["ntheta"], kw["nphi"])
        with lock:
            out[0] = plan.synth(np.ascontiguousarray(alm[0], dtype=np.complex128))
        return
    ducc0.sht.synthesis_2d(
        alm=alm, map=out, spin=kw["spin"], lmax=kw["lmax"], mmax=kw["lmax"], geometry="GL",
        ntheta=kw["ntheta"], nphi=kw["nphi"], nthreads=kw["nthreads"],
    )


def _gl_analysis(maps: np.ndarray, out: np.ndarray, kw: dict) -> None:
    """`out = Y^T W maps`, the exact GL analysis (`ducc0`, or SHTns for spin 0)."""
    if kw["backend"] == "shtns":
        plan, lock = _shtns_plan(kw["lmax"], maps.shape[1], maps.shape[2])
        with lock:
            out[0] = plan.analys(np.ascontiguousarray(maps[0], dtype=np.float64))
        return
    ducc0.sht.analysis_2d(
        map=maps, alm=out, spin=kw["spin"], lmax=kw["lmax"], mmax=kw["lmax"], geometry="GL", nthreads=kw["nthreads"]
    )


def _gl_adjoint_synthesis(maps: np.ndarray, out: np.ndarray, kw: dict) -> None:
    """`out = Y^T maps`; with SHTns, the analysis of `maps / W`."""
    if kw["backend"] == "shtns":
        w = gl_weights(maps.shape[1], maps.shape[2])[:, None]
        _gl_analysis(maps / w, out, kw)
        return
    ducc0.sht.adjoint_synthesis_2d(
        map=maps, alm=out, spin=kw["spin"], lmax=kw["lmax"], mmax=kw["lmax"], geometry="GL", nthreads=kw["nthreads"]
    )


def _gl_adjoint_analysis(alm: np.ndarray, out: np.ndarray, kw: dict) -> None:
    """`out = W Y alm`; with SHTns, the synthesis weighted by the pixel areas."""
    if kw["backend"] == "shtns":
        _gl_synthesis(alm, out, kw)
        out *= gl_weights(kw["ntheta"], kw["nphi"])[:, None]
        return
    ducc0.sht.adjoint_analysis_2d(
        alm=alm, map=out, spin=kw["spin"], lmax=kw["lmax"], mmax=kw["lmax"], geometry="GL",
        ntheta=kw["ntheta"], nphi=kw["nphi"], nthreads=kw["nthreads"],
    )


def _gl_syn_2d_impl(out, args, kwargs_dump):
    (alm,) = args
    _gl_synthesis(alm, out[0], load_kwargs(kwargs_dump))


def _gl_syn_2d_T_impl(out, args, kwargs_dump):
    (maps,) = args
    kw = load_kwargs(kwargs_dump)
    _gl_adjoint_synthesis(maps, out[0], kw)
    _scale_and_conj_2_inplace(out[0], kw["lmax"])


def _gl_adj_syn_2d_impl(out, args, kwargs_dump):
    (maps,) = args
    _gl_adjoint_synthesis(maps, out[0], load_kwargs(kwargs_dump))


def _gl_adj_syn_2d_T_impl(out, args, kwargs_dump):
    (alm,) = args
    kw = load_kwargs(kwargs_dump)
    _gl_synthesis(_scale_and_conj_half(alm, kw["lmax"]), out[0], kw)


def _gl_ana_2d_impl(out, args, kwargs_dump):
    (maps,) = args
    _gl_analysis(maps, out[0], load_kwargs(kwargs_dump))


def _gl_ana_2d_T_impl(out, args, kwargs_dump):
    (alm,) = args
    kw = load_kwargs(kwargs_dump)
    _gl_adjoint_analysis(_scale_and_conj_half(alm, kw["lmax"]), out[0], kw)


def _gl_adj_ana_2d_impl(out, args, kwargs_dump):
    (alm,) = args
    _gl_adjoint_analysis(alm, out[0], load_kwargs(kwargs_dump))


def _gl_adj_ana_2d_T_impl(out, args, kwargs_dump):
    (maps,) = args
    kw = load_kwargs(kwargs_dump)
    _gl_analysis(maps, out[0], kw)
    _scale_and_conj_2_inplace(out[0], kw["lmax"])


def _gl_2d_map_abstract(*args, **kwargs):
    (alm,) = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    return (((ncomp, kwargs["ntheta"], kwargs["nphi"]), _real_dtype(alm.dtype)),)


def _gl_2d_alm_abstract(*args, **kwargs):
    (maps,) = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    lmax = kwargs["lmax"]
    return (((ncomp, nalm(lmax)), _complex_dtype(maps.dtype)),)


_gl_syn_2d_prim = get_linear_call(
    _gl_syn_2d_impl, _gl_syn_2d_T_impl, _gl_2d_map_abstract, _gl_2d_alm_abstract
)
_gl_adj_syn_2d_prim = get_linear_call(
    _gl_adj_syn_2d_impl, _gl_adj_syn_2d_T_impl, _gl_2d_alm_abstract, _gl_2d_map_abstract
)
_gl_ana_2d_prim = get_linear_call(
    _gl_ana_2d_impl, _gl_ana_2d_T_impl, _gl_2d_alm_abstract, _gl_2d_map_abstract
)
_gl_adj_ana_2d_prim = get_linear_call(
    _gl_adj_ana_2d_impl, _gl_adj_ana_2d_T_impl, _gl_2d_map_abstract, _gl_2d_alm_abstract
)


def alm2map_gl(
    alm: jax.Array,
    lmax: int | None = None,
    *,
    spin: int = 0,
    ntheta: int | None = None,
    nphi: int | None = None,
    oversample: float = 1.0,
    nthreads: int = 1,
    backend: str = "ducc0",
) -> jax.Array:
    """Synthesize complex `alm` onto a 2D Gauss-Legendre grid `(ntheta, nphi)` (or `(2, ntheta, nphi)`).

    `backend` selects `"ducc0"` (default CPU), `"gpu"` (zero-dependency NVRTC CUDA kernel for
    spin 0 and 2), `"auto"` (`"gpu"` when CUDA + `libnvrtc` are available, else `"ducc0"`),
    or `"shtns"` (spin-0 SHTns).
    """
    ncomp, resolved = _check_gl_backend(spin, backend)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    if ntheta is None or nphi is None:
        nt_def, np_def = gl_shape(lmax, oversample=oversample)
        ntheta = nt_def if ntheta is None else int(ntheta)
        nphi = np_def if nphi is None else int(nphi)

    alm_2d = alm_2d.astype(_complex_dtype(alm_2d.dtype))
    if not isinstance(alm_2d, jax.core.Tracer):
        if resolved == "gpu":
            inp = alm_2d[0] if spin == 0 else alm_2d
            res = _gpu_sht.alm2map_gl_gpu(inp, lmax=int(lmax), spin=int(spin), ntheta=int(ntheta), nphi=int(nphi))
            return res if squeeze or spin != 0 else res[None, :, :]
        if resolved == "ducc0" and jax.devices()[0].platform == "gpu":
            maps_np = ducc0.sht.synthesis_2d(
                alm=np.asarray(alm_2d),
                lmax=int(lmax),
                mmax=int(lmax),
                spin=int(spin),
                geometry="GL",
                ntheta=int(ntheta),
                nphi=int(nphi),
                nthreads=int(nthreads),
            )
            return jnp.asarray(maps_np[0] if squeeze else maps_np)
    (maps,) = _gl_syn_2d_prim(
        alm_2d,
        lmax=int(lmax),
        spin=int(spin),
        ntheta=int(ntheta),
        nphi=int(nphi),
        nthreads=int(nthreads),
        backend=resolved if resolved != "gpu" else "ducc0",
    )
    return maps[0] if squeeze else maps


def adjoint_alm2map_gl(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    nthreads: int = 1,
    backend: str = "ducc0",
) -> jax.Array:
    """Exact spherical-harmonic adjoint of `alm2map_gl` (`ducc0.sht.adjoint_synthesis_2d`)."""
    ncomp, resolved = _check_gl_backend(spin, backend)
    maps = jnp.asarray(maps)
    squeeze = spin == 0 and maps.ndim == 2
    maps_3d = maps[None, :, :] if squeeze else maps
    if maps_3d.ndim != 3 or maps_3d.shape[0] != ncomp:
        raise ValueError(f"Expected GL map shape {(ncomp, 'ntheta', 'nphi')}, got {maps_3d.shape}")
    ntheta, nphi = int(maps_3d.shape[1]), int(maps_3d.shape[2])
    if not isinstance(maps_3d, jax.core.Tracer):
        if resolved == "gpu":
            inp = maps_3d[0] if spin == 0 else maps_3d
            res = _gpu_sht.map2alm_gl_gpu(inp, lmax=int(lmax), spin=int(spin), adjoint=True)
            return res if squeeze or spin != 0 else res[None, :]
        if resolved == "ducc0" and jax.devices()[0].platform == "gpu":
            alm_np = ducc0.sht.adjoint_synthesis_2d(
                map=np.asarray(maps_3d),
                lmax=int(lmax),
                mmax=int(lmax),
                spin=int(spin),
                geometry="GL",
                nthreads=int(nthreads),
            )
            return jnp.asarray(alm_np[0] if squeeze else alm_np)
    (alm,) = _gl_adj_syn_2d_prim(
        maps_3d,
        lmax=int(lmax),
        spin=int(spin),
        ntheta=ntheta,
        nphi=nphi,
        nthreads=int(nthreads),
        backend=resolved if resolved != "gpu" else "ducc0",
    )
    return alm[0] if squeeze else alm


def map2alm_gl(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    nthreads: int = 1,
    backend: str = "ducc0",
) -> jax.Array:
    """Exact single-pass Gauss-Legendre spherical harmonic analysis (`ducc0.sht.analysis_2d`).

    Inverts `alm2map_gl` to machine precision in one pass (requires `ntheta >= lmax + 1`
    and `nphi >= 2 * lmax + 1`), with exact single-pass VJP via `ducc0.sht.adjoint_analysis_2d`.
    `backend` as in `alm2map_gl`.
    """
    ncomp, resolved = _check_gl_backend(spin, backend)
    maps = jnp.asarray(maps)
    squeeze = spin == 0 and maps.ndim == 2
    maps_3d = maps[None, :, :] if squeeze else maps
    if maps_3d.ndim != 3 or maps_3d.shape[0] != ncomp:
        raise ValueError(f"Expected GL map shape {(ncomp, 'ntheta', 'nphi')}, got {maps_3d.shape}")
    ntheta, nphi = int(maps_3d.shape[1]), int(maps_3d.shape[2])
    if ntheta < lmax + 1 or nphi < 2 * lmax + 1:
        raise ValueError(
            f"GL grid {(ntheta, nphi)} too small for exact analysis at lmax={lmax} "
            f"(need ntheta >= {lmax + 1}, nphi >= {2 * lmax + 1})"
        )
    if not isinstance(maps_3d, jax.core.Tracer):
        if resolved == "gpu":
            inp = maps_3d[0] if spin == 0 else maps_3d
            res = _gpu_sht.map2alm_gl_gpu(inp, lmax=int(lmax), spin=int(spin), adjoint=False)
            return res if squeeze or spin != 0 else res[None, :]
        if resolved == "ducc0" and jax.devices()[0].platform == "gpu":
            alm_np = ducc0.sht.analysis_2d(
                map=np.asarray(maps_3d),
                lmax=int(lmax),
                mmax=int(lmax),
                spin=int(spin),
                geometry="GL",
                nthreads=int(nthreads),
            )
            return jnp.asarray(alm_np[0] if squeeze else alm_np)
    (alm,) = _gl_ana_2d_prim(
        maps_3d,
        lmax=int(lmax),
        spin=int(spin),
        ntheta=ntheta,
        nphi=nphi,
        nthreads=int(nthreads),
        backend=resolved if resolved != "gpu" else "ducc0",
    )
    return alm[0] if squeeze else alm


def adjoint_map2alm_gl(
    alm: jax.Array,
    ntheta: int,
    nphi: int,
    lmax: int | None = None,
    *,
    spin: int = 0,
    nthreads: int = 1,
    backend: str = "ducc0",
) -> jax.Array:
    """Exact adjoint of `map2alm_gl` (`ducc0.sht.adjoint_analysis_2d`).

    Satisfies `<map2alm_gl(m), a>_alm == <m, adjoint_map2alm_gl(a)>_pix` to machine precision.
    """
    ncomp, resolved = _check_gl_backend(spin, backend)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    alm_2d = alm_2d.astype(_complex_dtype(alm_2d.dtype))
    if resolved == "gpu" and not isinstance(alm_2d, jax.core.Tracer):
        inp = alm_2d[0] if spin == 0 else alm_2d
        syn = _gpu_sht.alm2map_gl_gpu(inp, lmax=int(lmax), spin=int(spin), ntheta=int(ntheta), nphi=int(nphi))
        w = jnp.asarray(gl_weights(int(ntheta), int(nphi)), dtype=syn.dtype)
        res = syn * (w[:, None] if spin == 0 else w[None, :, None])
        return res if squeeze or spin != 0 else res[None, :, :]
    (maps,) = _gl_adj_ana_2d_prim(
        alm_2d,
        lmax=int(lmax),
        spin=int(spin),
        ntheta=int(ntheta),
        nphi=int(nphi),
        nthreads=int(nthreads),
        backend=resolved if resolved != "gpu" else "ducc0",
    )
    return maps[0] if squeeze else maps


# ---------------------------------------------------------------------------
# Off-grid general SHT primitives (`ducc0.sht.synthesis_general`)
# ---------------------------------------------------------------------------


def _general_sht_impl(out, args, kwargs_dump):
    loc, alm = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.synthesis_general(
        alm=alm,
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        loc=np.ascontiguousarray(loc, dtype=np.float64),
        epsilon=kw["epsilon"],
        nthreads=kw["nthreads"],
        map=out[0],
    )


def _general_sht_T_impl(out, args, kwargs_dump):
    loc, values = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.adjoint_synthesis_general(
        map=values,
        alm=out[0],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        loc=np.ascontiguousarray(loc, dtype=np.float64),
        epsilon=kw["epsilon"],
        nthreads=kw["nthreads"],
    )
    _scale_and_conj_2_inplace(out[0], lmax)


def _general_sht_adj_impl(out, args, kwargs_dump):
    loc, values = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    ducc0.sht.adjoint_synthesis_general(
        map=values,
        alm=out[0],
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        loc=np.ascontiguousarray(loc, dtype=np.float64),
        epsilon=kw["epsilon"],
        nthreads=kw["nthreads"],
    )


def _general_sht_adj_T_impl(out, args, kwargs_dump):
    loc, alm = args
    kw = load_kwargs(kwargs_dump)
    lmax = kw["lmax"]
    alm_in = _scale_and_conj_half(alm, lmax)
    ducc0.sht.synthesis_general(
        alm=alm_in,
        spin=kw["spin"],
        lmax=lmax,
        mmax=lmax,
        loc=np.ascontiguousarray(loc, dtype=np.float64),
        epsilon=kw["epsilon"],
        nthreads=kw["nthreads"],
        map=out[0],
    )


def _general_sht_abstract(*args, **kwargs):
    loc, alm = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    return (((ncomp, loc.shape[0]), _real_dtype(alm.dtype)),)


def _general_sht_abstract_T(*args, **kwargs):
    _, values = args
    ncomp = 1 if kwargs["spin"] == 0 else 2
    lmax = kwargs["lmax"]
    return (((ncomp, nalm(lmax)), _complex_dtype(values.dtype)),)


_general_sht_prim = get_linear_call(
    _general_sht_impl,
    _general_sht_T_impl,
    _general_sht_abstract,
    _general_sht_abstract_T,
    first_n_args_fixed=1,
)

_general_sht_T_prim = get_linear_call(
    _general_sht_adj_impl,
    _general_sht_adj_T_impl,
    _general_sht_abstract_T,
    _general_sht_abstract,
    first_n_args_fixed=1,
)


def _ra_dec_to_loc(ra: ArrayLike, dec: ArrayLike) -> jax.Array:
    """Convert ICRS `(ra, dec)` in degrees to `(N, 2)` `(colatitude, longitude)` in radians."""
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    ra = jnp.asarray(ra, dtype=dtype)
    dec = jnp.asarray(dec, dtype=dtype)
    if ra.ndim != 1 or dec.shape != ra.shape:
        raise ValueError(
            f"Expected matching 1D ra and dec arrays, got {ra.shape} and {dec.shape}"
        )
    theta = jnp.deg2rad(90.0 - dec)
    phi = jnp.deg2rad(jnp.mod(ra, 360.0))
    return jnp.stack([theta, phi], axis=-1)


def _default_epsilon(dtype, epsilon: float | None) -> float:
    if epsilon is not None:
        return float(epsilon)
    return 1e-5 if jnp.dtype(dtype) == jnp.float32 else 1e-10


def synthesis_points(
    alm: ArrayLike,
    ra: ArrayLike,
    dec: ArrayLike,
    lmax: int | None = None,
    *,
    spin: int = 0,
    epsilon: float | None = None,
    nthreads: int = 1,
    device: str = "cpu",
) -> jax.Array:
    """Evaluate spin-0 or spin-2 `alm` at arbitrary `(ra, dec)` positions in degrees.

    Backed by `ducc0.sht.synthesis_general` on CPU (with exact JVP/VJP via
    `ducc0.sht.adjoint_synthesis_general`) or the footprint-restricted NVRTC GPU
    kernel (`device="gpu"` / `"auto"` for `float32` / `complex64`), with no
    HEALPix pixel window.

    For `spin=0`, `alm` has shape `(nalm,)` (returning `(N,)`) or `(1, nalm)`
    (returning `(1, N)`). For `spin=2`, `alm` has shape `(2, nalm)` (`[E, B]`)
    and returns `(2, N)` (`[Q, U]` / `[gamma1, gamma2]` in HEALPix convention).
    """
    ncomp = _check_spin(spin)
    alm = jnp.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    resolved_dev = _gpu_sht.resolve_device(device)
    is_traced = any(isinstance(x, jax.core.Tracer) for x in (alm_2d, ra, dec))
    rdtype = _real_dtype(alm_2d.dtype)
    if (
        resolved_dev == "gpu"
        and not is_traced
        and spin in (0, 2)
        and rdtype == jnp.float32
        and (epsilon is None or float(epsilon) >= 1e-5)
    ):
        if spin == 0:
            k_out, _, _ = _gpu_sht.synthesis_points_kqu_gpu(
                alm_2d[0], None, ra, dec, lmax=int(lmax)
            )
            assert k_out is not None
            return k_out if squeeze else k_out[None, :]
        _, q_out, u_out = _gpu_sht.synthesis_points_kqu_gpu(
            None, alm_2d, ra, dec, lmax=int(lmax)
        )
        assert q_out is not None and u_out is not None
        return jnp.stack([q_out, u_out], axis=0)

    loc = _ra_dec_to_loc(ra, dec)
    if loc.shape[0] == 0:
        out = jnp.zeros((ncomp, 0), dtype=rdtype)
        return out[0] if squeeze else out

    eps = _default_epsilon(rdtype, epsilon)
    alm_2d = alm_2d.astype(_complex_dtype(alm_2d.dtype))
    if not is_traced and jax.devices()[0].platform == "gpu":
        vals_np = ducc0.sht.synthesis_general(
            alm=np.asarray(alm_2d),
            spin=int(spin),
            lmax=int(lmax),
            mmax=int(lmax),
            loc=np.asarray(loc, dtype=np.float64),
            epsilon=eps,
            nthreads=int(nthreads),
        )
        return jnp.asarray(vals_np[0] if squeeze else vals_np)
    (values,) = _general_sht_prim(
        loc,
        alm_2d,
        lmax=int(lmax),
        spin=int(spin),
        epsilon=eps,
        nthreads=int(nthreads),
    )
    return values[0] if squeeze else values


def adjoint_synthesis_points(
    values: ArrayLike,
    ra: ArrayLike,
    dec: ArrayLike,
    lmax: int,
    *,
    spin: int = 0,
    epsilon: float | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Exact spherical-harmonic adjoint of `synthesis_points` (`ducc0.sht.adjoint_synthesis_general`).

    Satisfies `<synthesis_points(a, ra, dec), v>_pts == <a, adjoint_synthesis_points(v, ra, dec)>_alm`
    to machine precision.

    For `spin=0`, `values` has shape `(N,)` (returning `(nalm,)`) or `(1, N)`
    (returning `(1, nalm)`). For `spin=2`, `values` has shape `(2, N)` and
    returns `(2, nalm)` (`[E, B]`).
    """
    ncomp = _check_spin(spin)
    values = jnp.asarray(values)
    squeeze = spin == 0 and values.ndim == 1
    values_2d = values[None, :] if squeeze else values
    loc = _ra_dec_to_loc(ra, dec)
    if values_2d.shape != (ncomp, loc.shape[0]):
        raise ValueError(
            f"Expected values shape {(ncomp, loc.shape[0])}, got {values_2d.shape}"
        )
    if loc.shape[0] == 0:
        out = jnp.zeros((ncomp, nalm(lmax)), dtype=_complex_dtype(values_2d.dtype))
        return out[0] if squeeze else out

    eps = _default_epsilon(values_2d.dtype, epsilon)
    (alm,) = _general_sht_T_prim(
        loc,
        values_2d,
        lmax=int(lmax),
        spin=int(spin),
        epsilon=eps,
        nthreads=int(nthreads),
    )
    return alm[0] if squeeze else alm


# ---------------------------------------------------------------------------
# Precomputed oversampled sphere planes for streaming point evaluation
# ---------------------------------------------------------------------------


def _ra_dec_to_theta_phi_np(
    ra,
    dec,
    *,
    th_out: np.ndarray | None = None,
    ph_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert ICRS `(ra, dec)` degrees to contiguous `float64` `(theta, phi)` radians."""
    ra_np = np.asarray(ra, dtype=np.float64)
    dec_np = np.asarray(dec, dtype=np.float64)
    if ra_np.ndim != 1 or dec_np.shape != ra_np.shape:
        raise ValueError(
            f"Expected matching 1D ra and dec arrays, got {ra_np.shape} and {dec_np.shape}"
        )
    if th_out is None:
        th_out = np.empty(ra_np.shape[0], dtype=np.float64)
    if ph_out is None:
        ph_out = np.empty(ra_np.shape[0], dtype=np.float64)
    np.subtract(90.0, dec_np, out=th_out)
    np.deg2rad(th_out, out=th_out)
    np.clip(th_out, 0.0, math.pi, out=th_out)
    np.mod(ra_np, 360.0, out=ph_out)
    np.deg2rad(ph_out, out=ph_out)
    return th_out, ph_out


def prepare_synthesis_points(
    alm: np.ndarray | jax.Array,
    lmax: int | None = None,
    *,
    spin: int = 0,
    epsilon: float | None = None,
    nthreads: int = 1,
    npoints_estimate: int = 100_000_000,
) -> dict:
    """Precompute oversampled sphere plane(s) once for streaming off-grid synthesis.

    Runs the Legendre transform and azimuthal FFT once via
    `ducc0.totalconvolve.ConvolverPlan.getPlane` (the same `SphereInterpol`
    engine backing `ducc0.sht.synthesis_general`), returning pre-deconvolved
    real oversampled plane(s) that `eval_prepared_points` interpolates across
    arbitrary `(ra, dec)` row blocks using `float64` coordinates.
    """
    if spin not in (0, 2):
        raise ValueError(f"prepare_synthesis_points only supports spin 0 and 2, got spin={spin}")
    ncomp = _check_spin(spin)
    alm_np = np.asarray(alm)
    if lmax is None:
        lmax = alm_size_to_lmax(alm_np.shape[-1])
    lmax = int(lmax)
    squeeze = spin == 0 and alm_np.ndim == 1
    alm_2d = alm_np[None, :] if squeeze else alm_np
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    rdtype = np.dtype(np.float32 if alm_2d.dtype in (np.float32, np.complex64) else np.float64)
    eps = _default_epsilon(rdtype, epsilon)
    nt = int(nthreads)
    npts = max(int(npoints_estimate), 1)

    if spin == 2 and lmax < 2:
        return {
            "plan": None,
            "planes": None,
            "spin": spin,
            "squeeze": squeeze,
            "rdtype": rdtype,
            "npsi": 0,
        }

    p0 = ducc0.totalconvolve.ConvolverPlan(
        lmax=lmax, kmax=0, npoints=npts, epsilon=eps, nthreads=nt
    )
    npsi = p0.Npsi()
    dummy = np.zeros((npsi, 1, 1), dtype=np.float64)
    dummy[0, 0, 0] = 1.0
    p0.prepPsi(dummy)
    psi_scale = float(dummy[0, 0, 0])

    if spin == 0:
        ell = np.arange(lmax + 1, dtype=np.float64)
        blm = np.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi)).astype(np.complex128)
        planes = np.empty((1, p0.Ntheta(), p0.Nphi()), dtype=np.float64)
        p0.getPlane(np.ascontiguousarray(alm_2d[0], dtype=np.complex128), blm, 0, planes)
        planes *= psi_scale
    else:
        p2 = ducc0.totalconvolve.ConvolverPlan(
            lmax=lmax, kmax=2, npoints=npts, epsilon=eps, nthreads=nt
        )
        nalm_b = 3 * lmax
        m2_start = 2 * lmax + 1
        ell2 = np.arange(2, lmax + 1, dtype=np.float64)
        amp = -np.sqrt((2.0 * ell2 + 1.0) / (4.0 * math.pi))
        planes = np.zeros((2, p2.Ntheta(), p2.Nphi()), dtype=np.float64)
        if np.any(alm_2d[0]):
            blm_e = np.zeros(nalm_b, dtype=np.complex128)
            blm_e[m2_start:] = amp
            p2.getPlane(np.ascontiguousarray(alm_2d[0], dtype=np.complex128), blm_e, 2, planes)
        if np.any(alm_2d[1]):
            blm_b = np.zeros(nalm_b, dtype=np.complex128)
            blm_b[m2_start:] = 1j * amp
            planes_b = np.empty_like(planes)
            p2.getPlane(np.ascontiguousarray(alm_2d[1], dtype=np.complex128), blm_b, 2, planes_b)
            planes += planes_b
            del planes_b
        planes *= psi_scale

    return {
        "plan": p0,
        "planes": planes,
        "spin": spin,
        "squeeze": squeeze,
        "rdtype": rdtype,
        "npsi": npsi,
    }


def _eval_prepared_theta_phi(
    prepared: dict,
    theta: np.ndarray,
    phi: np.ndarray,
    psi: np.ndarray,
    out_bufs: tuple[np.ndarray, ...],
) -> None:
    """Interpolate prepared sphere plane(s) into `out_bufs` (`float64` 1D views)."""
    n_pts = theta.shape[0]
    if n_pts == 0:
        return
    plan = prepared["plan"]
    planes = prepared["planes"]
    if plan is None or planes is None:
        for buf in out_bufs:
            buf[:n_pts] = 0.0
        return
    npsi = prepared["npsi"]
    nt, nph = planes.shape[1], planes.shape[2]
    for c, buf in enumerate(out_bufs):
        view = np.broadcast_to(planes[c : c + 1], (npsi, nt, nph))
        plan.interpol(view, 0, 0, theta, phi, psi, buf[:n_pts])


def eval_prepared_points(
    prepared: dict,
    ra: np.ndarray | jax.Array,
    dec: np.ndarray | jax.Array,
) -> np.ndarray:
    """Evaluate plane(s) from `prepare_synthesis_points` at `(ra, dec)` degrees."""
    th, ph = _ra_dec_to_theta_phi_np(ra, dec)
    n_pts = th.shape[0]
    spin = prepared["spin"]
    squeeze = prepared["squeeze"]
    rdtype = prepared["rdtype"]
    ncomp = 1 if spin == 0 else 2
    if n_pts == 0:
        return np.empty((0,) if squeeze else (ncomp, 0), dtype=rdtype)

    psi = np.zeros(n_pts, dtype=np.float64)
    if spin == 0:
        buf = np.empty(n_pts, dtype=np.float64)
        _eval_prepared_theta_phi(prepared, th, ph, psi, (buf,))
        out = buf if rdtype == np.float64 else buf.astype(rdtype)
        return out if squeeze else out[None, :]

    b0 = np.empty(n_pts, dtype=np.float64)
    b1 = np.empty(n_pts, dtype=np.float64)
    _eval_prepared_theta_phi(prepared, th, ph, psi, (b0, b1))
    out = np.empty((2, n_pts), dtype=rdtype)
    out[0] = b0
    out[1] = b1
    return out
