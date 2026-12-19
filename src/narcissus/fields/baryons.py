"""Baryonic feedback on the matter power spectrum and on matter shells.

Gas expelled from haloes by active galactic nuclei and supernovae lowers the
matter power spectrum by up to tens of percent at $k \\gtrsim 0.1\\,{\\rm Mpc}^{-1}$.
Feedback enters `narcissus` as a suppression $S(k, z) = P_{\\rm bary}/P_{\\rm DMO}$
applied to the matter power spectrum `pk_fn(cosmo, k, z)` that
`theory.shell_cls_from_pk` projects onto shells, so every downstream field
(lognormal shells, convergence, shear, galaxy positions) carries it, and
gradients flow from the feedback parameters to the maps.

Three suppression models are provided, all JAX and differentiable:

- `bcemu_suppression`: the BCemu2025 neural-network emulator of the
  baryonification model (Schneider & Teyssier 2015; Giri & Schneider 2021),
  eight parameters, evaluated from BCemu's own weight files.
- `amod_pk`: the one-parameter mixing $P = P_{\\rm L} + A_{\\rm mod}(P_{\\rm NL} - P_{\\rm L})$
  of Amon & Efstathiou (2022).
- HMcode-2020 with $\\log_{10} T_{\\rm AGN}$, which is `theory.make_cloelib_pk(nonlinear_model="mead2020_feedback")`.

For shells that were not drawn from spectra (for example N-body shells),
`suppress_shells` applies the same feedback as a harmonic filter.

`diffuse_electron_shells` gives the diffuse gas (free electrons outside haloes) of
particle shells in the hybrid effective field theory of Raikman et al. (2026): the
matter filtered by a pressure-smoothing Lorentzian plus a linear Lagrangian bias term.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from ..cosmology import theory
from . import sht

__all__ = [
    "BCEMU_PARAMS",
    "BCemu",
    "load_bcemu",
    "bcemu_suppression",
    "suppressed_pk",
    "amod_pk",
    "suppress_shells",
    "diffuse_electron_shells",
]

PkFn = Callable[[theory.Cosmology, jax.Array, jax.Array], jax.Array]

BCEMU_PARAMS = ("Theta_co", "log10Mc", "mu", "delta", "eta", "deta", "Nstar", "fb")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BCemu:
    """Weights of the BCemu2025 emulator stacked over its `(z, q2)` training grid.

    Every array leading axis is the grid point `(iz, iq)` flattened as
    `iz * len(q2_grid) + iq`. `k_h` is in $h\\,{\\rm Mpc}^{-1}$.
    """

    k_h: jax.Array
    z_grid: jax.Array
    q2_grid: jax.Array
    scaler_mean: jax.Array
    scaler_scale: jax.Array
    kernels: tuple[jax.Array, ...]
    biases: tuple[jax.Array, ...]
    pca_mean: jax.Array
    pca_components: jax.Array

    def tree_flatten(self):
        return (
            self.k_h, self.z_grid, self.q2_grid, self.scaler_mean, self.scaler_scale,
            self.kernels, self.biases, self.pca_mean, self.pca_components,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def load_bcemu(model_dir: str | Path) -> BCemu:
    """Read the BCemu2025 weight files into a `BCemu` pytree.

    `model_dir` holds `BCemu2025_meta.json` and the per-grid-point
    `BCemu2025_emulator_z*_q2_*.msgpack` and `BCemu2025_transforms_z*_q2_*.npz`
    files that `BCemu.download.download_emulators("BCemu2025")` fetches.
    Needs `msgpack` to decode the Flax parameter files.
    """
    import msgpack

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "BCemu2025_meta.json").read_text())
    if tuple(meta["param_names"]) != BCEMU_PARAMS:
        raise ValueError(f"unexpected BCemu parameters {meta['param_names']}")
    n_hidden = len(meta["architecture"]["hidden_layers"])

    def ext_hook(code, data):
        shape, dtype, raw = msgpack.unpackb(data, raw=False)
        return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape)

    fields: dict[str, list] = {k: [] for k in ("sm", "ss", "pm", "pc")}
    kernels = [[] for _ in range(n_hidden + 1)]
    biases = [[] for _ in range(n_hidden + 1)]
    for z in meta["z_grid"]:
        for q2 in meta["q2_grid"]:
            tag = f"z{z:.2f}_q2_{q2:.2f}"
            raw = (model_dir / f"BCemu2025_emulator_{tag}.msgpack").read_bytes()
            params = msgpack.unpackb(raw, ext_hook=ext_hook, raw=False, strict_map_key=False)
            layers = [f"hidden_{i}" for i in range(n_hidden)] + ["output"]
            for i, name in enumerate(layers):
                kernels[i].append(params[name]["kernel"])
                biases[i].append(params[name]["bias"])
            tr = np.load(model_dir / f"BCemu2025_transforms_{tag}.npz")
            fields["sm"].append(tr["scaler_mean"])
            fields["ss"].append(tr["scaler_scale"])
            fields["pm"].append(tr["pca_mean"])
            fields["pc"].append(tr["pca_components"])

    def stack(arrs):
        return jnp.asarray(np.stack(arrs).astype(np.float64))

    return BCemu(
        k_h=jnp.asarray(meta["k_values"], dtype=jnp.float64),
        z_grid=jnp.asarray(meta["z_grid"], dtype=jnp.float64),
        q2_grid=jnp.asarray(meta["q2_grid"], dtype=jnp.float64),
        scaler_mean=stack(fields["sm"]).reshape(-1, len(BCEMU_PARAMS)),
        scaler_scale=stack(fields["ss"]).reshape(-1, len(BCEMU_PARAMS)),
        kernels=tuple(stack(k) for k in kernels),
        biases=tuple(stack(b) for b in biases),
        pca_mean=stack(fields["pm"]).reshape(len(fields["pm"]), -1),
        pca_components=stack(fields["pc"]),
    )


def _bcemu_grid(emu: BCemu, params: jax.Array) -> jax.Array:
    """Suppression on the emulator's `k_h` at every `(z, q2)` grid point, `(Ngrid, Nk)`."""
    x = (params[None, :] - emu.scaler_mean) / emu.scaler_scale  # (G, P)
    for w, b in zip(emu.kernels[:-1], emu.biases[:-1]):
        x = jax.nn.relu(jnp.einsum("gi,gij->gj", x, w) + b)
    amp = jnp.einsum("gi,gij->gj", x, emu.kernels[-1]) + emu.biases[-1]
    return jnp.einsum("gi,gik->gk", amp, emu.pca_components) + emu.pca_mean


def _interp_weights(grid: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Lower index and linear weight of `x` on `grid`, clamped to the grid ends."""
    i = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, grid.shape[0] - 2)
    t = jnp.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, t


# @sc [decision:astrophysics_and_cmb.baryonic_feedback]
def bcemu_suppression(
    emu: BCemu,
    params: jax.Array,
    k: jax.Array,
    z: jax.Array,
    *,
    h: float | jax.Array,
    q2: float | jax.Array = 0.7,
) -> jax.Array:
    """Baryonic suppression $S(k, z)$ of the BCemu2025 emulator.

    Evaluates the emulator network at all of its `(z, q2)` training points,
    interpolates linearly in `q2` and `z` (as `BCemu2025.get_boost`), then
    linearly in $\\ln k$. Outside the trained range $S$ is held at its value at
    the highest `z` (3.04) and highest $k$ (12.5 $h$/Mpc), and tends to one
    below the lowest $k$ (0.034 $h$/Mpc), where feedback is negligible.
    Differentiable with respect to `params`, `k`, `z`, `h` and `q2`.

    Parameters
    ----------
    emu
        Emulator weights from `load_bcemu`.
    params
        The eight baryonification parameters in the order of `BCEMU_PARAMS`:
        `Theta_co, log10Mc, mu, delta, eta, deta, Nstar, fb`.
    k
        Wavenumbers in Mpc^-1, shape `(Nk,)` or `(Nz, Nk)`.
    z
        Redshifts, shape `(Nz,)`.
    h
        Dimensionless Hubble constant, converting `k` to $h$/Mpc.
    q2
        BCemu2025's secondary gas-profile parameter, within `[0.5, 1.0]`.

    Returns
    -------
    `(Nz, Nk)` suppression, dimensionless.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    z = jnp.atleast_1d(jnp.asarray(z, dtype=jnp.float64))
    grid = _bcemu_grid(emu, params).reshape(emu.z_grid.shape[0], emu.q2_grid.shape[0], -1)
    iq, tq = _interp_weights(emu.q2_grid, jnp.asarray(q2, dtype=jnp.float64))
    s_z = (1.0 - tq) * grid[:, iq] + tq * grid[:, iq + 1]  # (Nzg, Nkg)
    iz, tz = _interp_weights(emu.z_grid, z)
    s = (1.0 - tz)[:, None] * s_z[iz] + tz[:, None] * s_z[iz + 1]  # (Nz, Nkg)

    ln_kg = jnp.log(emu.k_h)
    ln_k = jnp.log(jnp.broadcast_to(jnp.asarray(k, dtype=jnp.float64) / h, (z.shape[0],) + jnp.shape(k)[-1:]))
    ln_k_ext = jnp.concatenate([ln_kg[:1] - jnp.log(10.0), ln_kg])
    s_ext = jnp.concatenate([jnp.ones((z.shape[0], 1)), s], axis=1)
    return jax.vmap(lambda lk, row: jnp.interp(lk, ln_k_ext, row))(ln_k, s_ext)


def suppressed_pk(
    pk_fn: PkFn,
    suppression: Callable[[theory.Cosmology, jax.Array, jax.Array], jax.Array],
) -> PkFn:
    """Wrap a power spectrum with a baryonic suppression: $P_{\\rm bary} = S(k, z)\\,P(k, z)$.

    Both callables follow the `pk_fn(cosmo, k, z)` convention of
    `theory.shell_cls_from_pk` (`k` in Mpc^-1, shape `(Nk,)` or `(Nz, Nk)`;
    returns `(Nz, Nk)`); a `z_max` attribute of `pk_fn` is kept. For example, with BCemu:

    `suppressed_pk(pk, lambda c, k, z: bcemu_suppression(emu, params, k, z, h=c.h))`.
    """

    def pk_bary(cosmo: theory.Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        return pk_fn(cosmo, k, z) * suppression(cosmo, k, z)

    if hasattr(pk_fn, "z_max"):
        pk_bary.z_max = pk_fn.z_max
    return pk_bary


def amod_pk(pk_lin_fn: PkFn, pk_nl_fn: PkFn, a_mod: float | jax.Array) -> PkFn:
    """One-parameter feedback of Amon & Efstathiou (2022): $P_{\\rm L} + A_{\\rm mod}(P_{\\rm NL} - P_{\\rm L})$.

    $A_{\\rm mod} = 1$ is the dark-matter-only nonlinear spectrum; values below
    one suppress the nonlinear growth (KiDS and DES cosmic shear prefer about
    0.8). Differentiable with respect to `a_mod`.
    """

    def pk(cosmo: theory.Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        p_lin = pk_lin_fn(cosmo, k, z)
        return p_lin + a_mod * (pk_nl_fn(cosmo, k, z) - p_lin)

    if hasattr(pk_nl_fn, "z_max"):
        pk.z_max = pk_nl_fn.z_max
    return pk


def suppress_shells(delta_alm: ArrayLike, cls_bary: ArrayLike, cls_dmo: ArrayLike) -> jax.Array:
    """Apply feedback to existing shells as the harmonic filter $\\sqrt{C^{\\rm bary}_\\ell / C^{\\rm DMO}_\\ell}$.

    Each shell's coefficients are multiplied by the square root of the ratio of
    its auto-spectra with and without feedback (`theory.shell_cls_from_pk` with
    a `suppressed_pk` and with the plain spectrum), so the shell auto-spectra
    become those with feedback. Differentiable with respect to all inputs.

    Parameters
    ----------
    delta_alm
        Shell overdensity coefficients, `(S, nalm)`.
    cls_bary, cls_dmo
        Shell spectra `(S, S, nl)` or their diagonals `(S, nl)`, `nl > lmax`.

    Returns
    -------
    `(S, nalm)` filtered coefficients.
    """
    delta_alm = jnp.asarray(delta_alm)
    lmax = sht.alm_size_to_lmax(delta_alm.shape[-1])

    def diag(c: ArrayLike) -> jax.Array:
        c = jnp.asarray(c)
        return (jnp.diagonal(c, axis1=0, axis2=1).T if c.ndim == 3 else c)[:, : lmax + 1]

    num, den = diag(cls_bary), diag(cls_dmo)
    ratio = jnp.where(den > 0.0, num / jnp.where(den > 0.0, den, 1.0), 1.0)
    ell, _ = sht.alm_ell_m(lmax)
    return delta_alm * jnp.sqrt(ratio)[:, ell].astype(delta_alm.real.dtype)


def diffuse_electron_shells(
    basis: dict,
    b1: jax.Array | float,
    cf2: jax.Array | float,
    chi_edges: Sequence[float],
    *,
    lmax: int,
    nthreads: int = 1,
) -> jax.Array:
    """Diffuse electron overdensity of particle shells, in the hybrid EFT of Raikman et al. (2026).

    $\\delta_e(\\mathbf{k}) = \\delta_m(\\mathbf{k}) / (1 + c_f^2 k^2) + b_1\\,[\\delta_L]^{\\rm ad}(\\mathbf{k})$
    (their Eq. 8): the matter is smoothed below the scale $c_f$ of feedback displacements,
    and the advected linear field $[\\delta_L]^{\\rm ad}$ (particles weighted by
    $D(a)\\,\\delta_L(\\mathbf{q})$, the `"delta"` basis shell of `nbody.pm_shells`)
    carries the linear Lagrangian bias of the gas, $b_{1,d}^L$, unfiltered. The power is
    then $P_{mm}/(1 + c_f^2 k^2)^2 + 2 b_1 P_{m\\delta}/(1 + c_f^2 k^2) + b_1^2 P_{\\delta\\delta}$;
    Raikman et al. keep only the terms to first order in $b_1$ and drop the filter on
    the cross term, which is of the same order. They fit FLAMINGO's diffuse gas to 1% up
    to $k = 1\\,h$/Mpc at $z = 0.5$ and $1.5\\,h$/Mpc at $z = 1$ with these two
    parameters per redshift, quoting $k$ in $h$/Mpc, so their $c_f$ is in Mpc/$h$.

    A shell mixes distances, and each multipole $\\ell$ of it holds wavenumbers
    $(\\ell + 1/2)/\\chi$ across its thickness, so the filter of each shell is the
    Lorentzian averaged over the shell's volume, $\\int \\chi^2 F\\,d\\chi / \\int \\chi^2 d\\chi$
    (16-point Gauss-Legendre). In the Limber approximation this underestimates the
    filtered auto-power where the filter changes across the shell, by 9% at
    $\\ell = 300$ and 20% at $\\ell = 1000$ for a shell at 100-200 Mpc/$h$ with
    $c_f = 0.5$ Mpc/$h$, and by less than 1% for shells beyond 800 Mpc/$h$ at
    $\\ell \\le 3000$; paint thinner nearby shells where that matters
    (`docs/studies/lagrangian-operators.md`). Linear in `b1`; differentiable with
    respect to `basis`, `b1` and `cf2`.

    Parameters
    ----------
    basis
        Dict with the `(S, npix)` basis shells `"1"` (`1 + delta_m`) and `"delta"`.
    b1
        Linear Lagrangian bias of the diffuse gas, scalar or per shell `(S,)`.
    cf2
        Squared smoothing length $c_f^2$ in Mpc^2 (Raikman et al.'s value in
        (Mpc/h)^2 divided by h^2), scalar or per shell `(S,)`.
    chi_edges
        `(S + 1,)` comoving shell edges in Mpc, those the basis was painted with.
    lmax
        Band limit of the filter.
    nthreads
        Threads of the spherical harmonic transform.

    Returns
    -------
    delta_e
        `(S, npix)` HEALPix RING maps, band-limited at `lmax`.
    """
    matter, linear = basis["1"] - 1.0, basis["delta"]
    n_shells, npix = matter.shape
    nside = sht.npix2nside(npix)
    ell = jnp.asarray(sht.alm_ell_m(lmax)[0], dtype=matter.dtype)
    b1 = jnp.broadcast_to(jnp.asarray(b1, dtype=matter.dtype), (n_shells,))
    cf2 = jnp.broadcast_to(jnp.asarray(cf2, dtype=matter.dtype), (n_shells,))
    edges = np.asarray(chi_edges, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(16)
    chi = 0.5 * (edges[:-1, None] + edges[1:, None]) + 0.5 * (edges[1:, None] - edges[:-1, None]) * x  # (S, 16)
    w = w * chi**2 / np.sum(w * chi**2, axis=1, keepdims=True)
    out = []
    for s in range(n_shells):
        k2 = ((ell[:, None] + 0.5) / jnp.asarray(chi[s], dtype=matter.dtype)) ** 2
        filt = jnp.sum(jnp.asarray(w[s], dtype=matter.dtype) / (1.0 + cf2[s] * k2), axis=1)
        alm = sht.map2alm(matter[s], lmax, nthreads=nthreads) * filt
        alm = alm + b1[s] * sht.map2alm(linear[s], lmax, nthreads=nthreads)
        out.append(sht.alm2map(alm, nside, lmax=lmax, nthreads=nthreads))
    return jnp.stack(out)
