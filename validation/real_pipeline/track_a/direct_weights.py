"""Rung 3: Direct differentiable per-object weights through the exact metacal estimator.

Trains smooth parametric weights ``w_theta(x) >= 0`` (quadratic log-weight and
small SiLU MLP) on the 200 dark-rc2 train tiles by exact gradient through the
4-arm x 5-branch metacalibration estimator (including full ``R_shear + R_sel``
and exact ``m``). Uses exact chunk-wise sufficient-statistic VJP accumulation
so all 10 training blocks (~12M arm-rows) are differentiated with < 600 MB RAM.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..cache import load_obs
from ..schema import ARMS, BRANCH_SUFFIX, BRANCHES, CACHE_DIR, G_IN, H_MCAL
from ..scorer import metacal_select, preselect_mask
from ..split import TRAIN_BLOCKS, load_split
from .features import (
    FEATURE_SETS,
    build_branch_view,
    extract_features,
    required_columns_for,
)

_ALL_BRANCH_LOAD_COLS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "FLAGS",
            "PRIMARY",
            "MASK_4_Stars",
            "N_EPOCH",
            "MAG_AUTO",
            "MAGERR_AUTO",
            "MAG_WIN",
            "FLUX_AUTO",
            "FLUX_APER",
            "FLUX_RADIUS",
            "SNR_WIN",
            "FWHM_IMAGE",
            "NGMIX_MCAL_TYPES_FAIL",
            "NGMIX_N_EPOCH",
            "NGMIX_N_EPOCH_FAILED",
            "NGMIX_N_EPOCH_INTERP",
            "NGMIX_NEIGHBOUR_FLAG",
            "NGMIX_MIN_DIST_INTERP",
            "NGMIX_MIN_DIST_NOISEFILL",
            "NGMIX_G1_PSF_ORIG_NOSHEAR",
            "NGMIX_G2_PSF_ORIG_NOSHEAR",
            "NGMIX_T_PSF_ORIG_NOSHEAR",
            "NGMIX_T_PSF_RECONV_NOSHEAR",
            "NEIGH_DIST_ARCSEC",
            "NEIGH_DMAG",
            "NEIGH_COUNT_2ARCSEC",
            "NEIGH_COUNT_5ARCSEC",
            "TILE_SEEING_FWHM",
            "TILE_DEPTH_MAG",
            "TILE_DET_DENSITY",
            *(
                f"{p}_{s}"
                for s in BRANCH_SUFFIX.values()
                for p in (
                    "NGMIX_G1",
                    "NGMIX_G2",
                    "NGMIX_G1_ERR",
                    "NGMIX_G2_ERR",
                    "NGMIX_FLAGS",
                    "NGMIX_T",
                    "NGMIX_T_ERR",
                    "NGMIX_FLUX",
                    "NGMIX_FLUX_ERR",
                )
            ),
        )
    )
)


def build_train_block_shards(
    shard_dir: Path,
    *,
    blocks: Sequence[int] = TRAIN_BLOCKS,
    cache_dir: Path = CACHE_DIR,
    sky_mask: str = "mask4",
) -> list[Path]:
    """Stream dark-rc2 tiles into compact per-block float32 shards for exact 4-arm training.

    Each block shard stores only rows passing ``preselect_mask & metacal_select``
    on at least one of the 5 metacal branches, keeping per-branch ngmix features
    separately from static observables so static columns are stored once per row.
    """
    shard_dir.mkdir(parents=True, exist_ok=True)
    sp = load_split()
    block_to_tiles: dict[int, list[str]] = {}
    for tile, blk in sp["tile_to_block"].items():
        block_to_tiles.setdefault(int(blk), []).append(tile)

    paths: list[Path] = []
    n_ngmix = len(FEATURE_SETS["ngmix_branch"])
    for blk in blocks:
        out_path = shard_dir / f"block_{blk:02d}.npz"
        paths.append(out_path)
        if out_path.exists():
            continue
        tiles = sorted(block_to_tiles[int(blk)])
        xb_list, xs_list, sel_list, eall_list, arm_list = [], [], [], [], []
        for tile in tiles:
            for ai, arm in enumerate(ARMS):
                obs = load_obs(
                    "dark_rc2", tile, arm, columns=_ALL_BRANCH_LOAD_COLS, cache_dir=cache_dir
                )
                pre = preselect_mask(obs, sky_mask=sky_mask)
                views = [build_branch_view(obs, BRANCH_SUFFIX[b]) for b in BRANCHES]
                sels = np.stack([pre & metacal_select(v) for v in views], axis=1)  # (N, 5)
                any_sel = np.any(sels, axis=1)
                if not np.any(any_sel):
                    continue

                # Extract 7 per-branch ngmix features for all 5 branches: (M, 5, 7)
                xb = np.stack(
                    [extract_features(v, "ngmix_branch", mask=any_sel) for v in views], axis=1
                )
                # Static features (all_obs after the first 7 ngmix_branch cols): (M, 27)
                x_all_ns = extract_features(views[0], "all_obs", mask=any_sel)
                xs = x_all_ns[:, n_ngmix:].astype(np.float32, copy=False)

                # Ellipticities on all 5 branches (for both Rung 3 and Rung 5): (M, 5, 2)
                e_all = np.stack(
                    [
                        np.column_stack(
                            [
                                np.nan_to_num(views[bi]["g1"][any_sel], nan=0.0),
                                np.nan_to_num(views[bi]["g2"][any_sel], nan=0.0),
                            ]
                        )
                        for bi in range(5)
                    ],
                    axis=1,
                ).astype(np.float32)

                xb_list.append(xb.astype(np.float16))
                xs_list.append(xs.astype(np.float16))
                sel_list.append(sels[any_sel])
                eall_list.append(e_all)
                arm_list.append(np.full(int(any_sel.sum()), ai, dtype=np.uint8))

        np.savez(
            out_path,
            x_branch=np.concatenate(xb_list, axis=0),
            x_static=np.concatenate(xs_list, axis=0),
            sel=np.concatenate(sel_list, axis=0),
            e_all=np.concatenate(eall_list, axis=0),
            arm=np.concatenate(arm_list, axis=0),
        )
        print(f"[shards] Wrote {out_path.name}: N={sum(len(a) for a in arm_list):,}", flush=True)
    return paths


def _feature_slice_spec(feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (branch_indices, static_indices) into (x_branch, x_static) for ``feature_set``."""
    ng_names = FEATURE_SETS["ngmix_branch"]
    st_names = FEATURE_SETS["all_obs"][len(ng_names) :]
    b_idx = [ng_names.index(n) for n in FEATURE_SETS[feature_set] if n in ng_names]
    s_idx = [st_names.index(n) for n in FEATURE_SETS[feature_set] if n in st_names]
    return np.array(b_idx, dtype=np.int64), np.array(s_idx, dtype=np.int64)


def compute_feature_stats(
    shard_paths: Sequence[Path], feature_set: str
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and std of ``feature_set`` over NOSHEAR-selected rows across shards."""
    b_idx, s_idx = _feature_slice_spec(feature_set)
    d = len(b_idx) + len(s_idx)
    n_tot = 0.0
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    for p in shard_paths:
        z = np.load(p)
        sel0 = z["sel"][:, 0]
        parts = []
        if len(b_idx):
            parts.append(z["x_branch"][sel0, 0, :][:, b_idx].astype(np.float64))
        if len(s_idx):
            parts.append(z["x_static"][sel0, :][:, s_idx].astype(np.float64))
        x = np.hstack(parts)
        n_tot += len(x)
        s1 += x.sum(axis=0)
        s2 += (x * x).sum(axis=0)
    mean = s1 / max(n_tot, 1.0)
    var = np.maximum(s2 / max(n_tot, 1.0) - mean * mean, 1e-6)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def _eval_log_weight_quad(
    params: dict[str, jax.Array], u: jax.Array, clip_c: float = 4.0
) -> jax.Array:
    """Quadratic log-weight ``C * tanh((alpha . u + 0.5 * u^T B u) / C)``."""
    alpha = params["alpha"]
    b_raw = params["B"]
    b_sym = 0.5 * (b_raw + b_raw.T)
    lin = u @ alpha
    quad = 0.5 * jnp.sum((u @ b_sym) * u, axis=-1)
    return clip_c * jnp.tanh((lin + quad) / clip_c)


def _eval_log_weight_mlp(
    params: list[tuple[jax.Array, jax.Array]], u: jax.Array, clip_c: float = 4.0
) -> jax.Array:
    """Small SiLU MLP log-weight ``C * tanh(mlp(u) / C)``."""
    h = u
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w_last, b_last = params[-1]
    out = (h @ w_last + b_last)[..., 0]
    return clip_c * jnp.tanh(out / clip_c)


def _weight_fn_for(family: str, clip_c: float = 4.0):
    if family == "quad":
        return lambda params, u: jnp.exp(_eval_log_weight_quad(params, u, clip_c=clip_c))
    if family == "mlp":
        return lambda params, u: jnp.exp(_eval_log_weight_mlp(params, u, clip_c=clip_c))
    raise ValueError(f"Unknown family {family!r}")


def _chunk_sufficient_stats(
    params: Any,
    u_b: jax.Array,  # (N, 5, D_b) standardized per-branch features
    u_s: jax.Array | None,  # (N, D_s) standardized static features (or None)
    sel: jax.Array,  # (N, 5) float32 0/1
    e_ns: jax.Array,  # (N, 2) float32
    rg: jax.Array,  # (N, 4) float32 (R11, R12, R21, R22)
    arm: jax.Array,  # (N,) int32 in 0..3
    *,
    family: str,
    clip_c: float = 4.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute exact 4-arm sufficient statistics matching ``scorer.py`` for one chunk."""
    w_fn = _weight_fn_for(family, clip_c=clip_c)
    if u_s is not None and u_s.shape[-1] > 0:
        u_s_exp = jnp.broadcast_to(u_s[:, None, :], (u_b.shape[0], 5, u_s.shape[-1]))
        u_all = jnp.concatenate([u_b, u_s_exp], axis=-1)
    else:
        u_all = u_b
    w_all = w_fn(params, u_all) * sel  # (N, 5)
    w0 = w_all[:, 0]
    w0_sq = w0 * w0
    e0 = e_ns[:, 0]
    e1 = e_ns[:, 1]
    e2_half = 0.5 * (e0 * e0 + e1 * e1)

    # Accumulate per arm via segment_sum (exact float32 -> cast to float64 outside)
    w_sum = jax.ops.segment_sum(w_all, arm, num_segments=4)  # (4, 5)
    w2_sum = jax.ops.segment_sum(w0_sq, arm, num_segments=4)  # (4,)
    e_ns_0 = jax.ops.segment_sum(w_all * e0[:, None], arm, num_segments=4)  # (4, 5)
    e_ns_1 = jax.ops.segment_sum(w_all * e1[:, None], arm, num_segments=4)  # (4, 5)
    e_ns_sum = jnp.stack([e_ns_0, e_ns_1], axis=-1)  # (4, 5, 2)
    rg_sum = jax.ops.segment_sum(w0[:, None] * rg, arm, num_segments=4)  # (4, 4)
    w2_e_sum = jax.ops.segment_sum(w0_sq[:, None] * e_ns, arm, num_segments=4)  # (4, 2)
    w2_e2_sum = jax.ops.segment_sum(w0_sq * e2_half, arm, num_segments=4)  # (4,)
    return w_sum, w2_sum, e_ns_sum, rg_sum, w2_e_sum, w2_e2_sum


def metrics_from_sufficient_stats(
    sums: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> dict[str, jax.Array]:
    """Exact differentiable replica of ``scorer._metrics_from_sums`` for weight-only candidates."""
    w_sum, w2_sum, e_ns_sum, rg_sum, w2_e_sum, w2_e2_sum = sums
    m_ns = e_ns_sum / jnp.maximum(w_sum[:, :, None], 1e-30)  # (4, 5, 2)
    r_sel_c0 = (m_ns[:, 1, :] - m_ns[:, 2, :]) / (2.0 * H_MCAL)  # (4, 2)
    r_sel_c1 = (m_ns[:, 3, :] - m_ns[:, 4, :]) / (2.0 * H_MCAL)  # (4, 2)
    r_sel = jnp.stack([r_sel_c0, r_sel_c1], axis=-1)  # (4, 2, 2)

    r_sh = (rg_sum / jnp.maximum(w_sum[:, 0:1], 1e-30)).reshape(4, 2, 2)
    r_tot = r_sh + r_sel  # (4, 2, 2)
    g_hat = jnp.linalg.solve(r_tot, m_ns[:, 0, :, None])[..., 0]  # (4, 2)

    m1 = (g_hat[0, 0] - g_hat[1, 0]) / (2.0 * G_IN) - 1.0
    m2 = (g_hat[2, 1] - g_hat[3, 1]) / (2.0 * G_IN) - 1.0
    m_val = 0.5 * (m1 + m2)

    r_tr = 0.5 * (r_tot[:, 0, 0] + r_tot[:, 1, 1])
    w0 = w_sum[:, 0]
    neff = (w0 * w0) / jnp.maximum(w2_sum, 1e-30)
    mean_e = m_ns[:, 0, :]
    var_e = (
        w2_e2_sum
        - (w2_e_sum[:, 0] * mean_e[:, 0] + w2_e_sum[:, 1] * mean_e[:, 1])
        + 0.5 * w2_sum * (mean_e[:, 0] ** 2 + mean_e[:, 1] ** 2)
    ) / jnp.maximum(w2_sum, 1e-30)
    var_e = jnp.maximum(var_e, 1e-12)
    sig_g = jnp.sqrt(var_e) / jnp.maximum(jnp.abs(r_tr), 1e-12)
    info = jnp.mean(neff / (sig_g * sig_g))
    return {
        "m": m_val,
        "m1": m1,
        "m2": m2,
        "R_shear": jnp.mean(0.5 * (r_sh[:, 0, 0] + r_sh[:, 1, 1])),
        "R_sel": jnp.mean(0.5 * (r_sel[:, 0, 0] + r_sel[:, 1, 1])),
        "R_total": jnp.mean(r_tr),
        "n_eff": jnp.mean(neff),
        "sigma_e": jnp.mean(jnp.sqrt(var_e)),
        "shear_info": info,
    }


def _l2_penalty(params: Any, family: str) -> jax.Array:
    if family == "quad":
        return jnp.sum(params["alpha"] ** 2) + jnp.sum(params["B"] ** 2)
    return sum(jnp.sum(w * w) for w, _ in params)


def _init_params(
    family: str, d: int, hidden: Sequence[int] = (32, 16), seed: int = 0
) -> Any:
    if family == "quad":
        return {"alpha": jnp.zeros((d,), jnp.float32), "B": jnp.zeros((d, d), jnp.float32)}
    key = jax.random.PRNGKey(seed)
    sizes = (d, *hidden, 1)
    keys = jax.random.split(key, len(sizes) - 1)
    params = []
    for i, (k, m, n) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = math.sqrt(1.0 / m) * (0.05 if i == len(sizes) - 2 else 1.0)
        params.append((jax.random.normal(k, (m, n), jnp.float32) * scale, jnp.zeros((n,), jnp.float32)))
    return params


@dataclass
class DirectWeightModel:
    """Serialized smooth direct differentiable weight model."""

    name: str
    feature_set: str
    family: str
    mean: np.ndarray
    scale: np.ndarray
    clip_c: float
    params: Any  # numpy arrays
    metadata: dict[str, Any]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        u = (np.asarray(x, dtype=np.float64) - self.mean.astype(np.float64)) / self.scale.astype(
            np.float64
        )
        c = float(self.clip_c)
        if self.family == "quad":
            alpha = self.params["alpha"].astype(np.float64)
            b_raw = self.params["B"].astype(np.float64)
            b_sym = 0.5 * (b_raw + b_raw.T)
            raw = u @ alpha + 0.5 * np.sum((u @ b_sym) * u, axis=-1)
        elif self.family == "mlp":
            h = u
            for w, b in self.params[:-1]:
                z = h @ w.astype(np.float64) + b.astype(np.float64)
                h = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))  # exact silu
            w_last, b_last = self.params[-1]
            raw = (h @ w_last.astype(np.float64) + b_last.astype(np.float64))[..., 0]
        else:
            raise ValueError(f"Unknown family {self.family!r}")
        return np.exp(c * np.tanh(raw / c))

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {
            "mean": np.asarray(self.mean, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
        }
        if self.family == "quad":
            arrays["alpha"] = np.asarray(self.params["alpha"], dtype=np.float32)
            arrays["B"] = np.asarray(self.params["B"], dtype=np.float32)
            n_layers = 0
        else:
            n_layers = len(self.params)
            for i, (w, b) in enumerate(self.params):
                arrays[f"w_{i}"] = np.asarray(w, dtype=np.float32)
                arrays[f"b_{i}"] = np.asarray(b, dtype=np.float32)
        meta = {
            "name": self.name,
            "feature_set": self.feature_set,
            "family": self.family,
            "clip_c": float(self.clip_c),
            "n_layers": n_layers,
            "metadata": self.metadata,
        }
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: Path) -> DirectWeightModel:
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        if meta["family"] == "quad":
            params: Any = {"alpha": data["alpha"], "B": data["B"]}
        else:
            params = [(data[f"w_{i}"], data[f"b_{i}"]) for i in range(meta["n_layers"])]
        return cls(
            name=meta["name"],
            feature_set=meta["feature_set"],
            family=meta["family"],
            mean=data["mean"],
            scale=data["scale"],
            clip_c=float(meta["clip_c"]),
            params=params,
            metadata=meta.get("metadata", {}),
        )


def make_direct_candidate(
    model: DirectWeightModel,
    *,
    name: str | None = None,
    sky_mask: str = "mask4",
):
    """Build a referee-compatible observable-only candidate from a ``DirectWeightModel``."""
    cname = name or model.name

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            x = extract_features(obs, model.feature_set, mask=sel)
            w[sel] = model.evaluate(x)
        return w

    candidate.name = cname  # type: ignore[attr-defined]
    candidate.required_columns = required_columns_for(model.feature_set)  # type: ignore[attr-defined]
    candidate.params = {  # type: ignore[attr-defined]
        "name": cname,
        "feature_set": model.feature_set,
        "family": model.family,
        "mean_sum": float(model.mean.sum()),
    }
    return candidate


def _load_shard_for_fs(
    path: Path,
    b_idx: np.ndarray,
    s_idx: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(path)
    nb = len(b_idx)
    u_b = (z["x_branch"][:, :, b_idx].astype(np.float32) - mean[:nb]) / scale[:nb]
    u_s = (
        (z["x_static"][:, s_idx].astype(np.float32) - mean[nb:]) / scale[nb:]
        if len(s_idx)
        else None
    )
    e_all = z["e_all"].astype(np.float32)
    e_ns = e_all[:, 0, :]
    inv_2h = np.float32(1.0 / (2.0 * H_MCAL))
    rg = np.column_stack(
        [
            (e_all[:, 1, 0] - e_all[:, 2, 0]) * inv_2h,
            (e_all[:, 3, 0] - e_all[:, 4, 0]) * inv_2h,
            (e_all[:, 1, 1] - e_all[:, 2, 1]) * inv_2h,
            (e_all[:, 3, 1] - e_all[:, 4, 1]) * inv_2h,
        ]
    ).astype(np.float32)
    rg = np.where(np.isfinite(rg), rg, np.float32(0.0))
    return (
        u_b,
        u_s,
        z["sel"].astype(np.float32),
        e_ns,
        rg,
        z["arm"].astype(np.int32),
    )


def train_direct_weight(
    shard_paths: Sequence[Path],
    *,
    name: str,
    feature_set: str,
    family: str = "quad",
    lambda_m: float = 0.0,
    weight_decay: float = 1e-4,
    hidden: Sequence[int] = (32, 16),
    clip_c: float = 4.0,
    steps: int = 80,
    lr: float = 0.05,
    sub_batch_rows: int = 400_000,
    seed: int = 0,
    preload: bool = False,
) -> DirectWeightModel:
    """Train a smooth direct differentiable weight over all training shards via exact VJP."""
    b_idx, s_idx = _feature_slice_spec(feature_set)
    mean, scale = compute_feature_stats(shard_paths, feature_set)
    d = len(b_idx) + len(s_idx)
    params = _init_params(family, d, hidden=hidden, seed=seed)

    @jax.jit
    def chunk_fwd(p, ub, us, sel, e_ns, rg, arm):
        return _chunk_sufficient_stats(
            p, ub, us, sel, e_ns, rg, arm, family=family, clip_c=clip_c
        )

    @jax.jit
    def chunk_vjp(p, ub, us, sel, e_ns, rg, arm, cotangents):
        _, vjp_fn = jax.vjp(
            lambda pp: _chunk_sufficient_stats(
                pp, ub, us, sel, e_ns, rg, arm, family=family, clip_c=clip_c
            ),
            p,
        )
        return vjp_fn(cotangents)[0]

    @jax.jit
    def outer_loss_and_grad(tot_sums, p):
        def _loss(s, pp):
            met = metrics_from_sufficient_stats(s)
            loss = -jnp.log(jnp.maximum(met["shear_info"], 1.0)) + lambda_m * (met["m"] ** 2)
            loss = loss + weight_decay * _l2_penalty(pp, family)
            return loss, met

        (loss, met), (g_sums, g_p) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(
            tot_sums, p
        )
        return loss, met, g_sums, g_p

    # Optionally preload shards into host memory when fitting on GPU / high-RAM node.
    cached_shards = (
        [_load_shard_for_fs(p, b_idx, s_idx, mean, scale) for p in shard_paths]
        if preload
        else None
    )

    def _iter_subchunks():
        for si, p in enumerate(shard_paths):
            ub, us, sel, e_ns, rg, arm = (
                cached_shards[si]
                if cached_shards is not None
                else _load_shard_for_fs(p, b_idx, s_idx, mean, scale)
            )
            n = len(arm)
            for s in range(0, n, sub_batch_rows):
                e = min(s + sub_batch_rows, n)
                yield (
                    jnp.asarray(ub[s:e]),
                    jnp.asarray(us[s:e]) if us is not None else None,
                    jnp.asarray(sel[s:e]),
                    jnp.asarray(e_ns[s:e]),
                    jnp.asarray(rg[s:e]),
                    jnp.asarray(arm[s:e]),
                )

    # Adam with cosine decay over exact full-dataset gradients
    m_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    v_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_loss = float("inf")
    best_params = params
    best_met: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        # Pass 1: exact forward sum across all 10 blocks
        tot: list[np.ndarray] | None = None
        for ub, us, sel, e_ns, rg, arm in _iter_subchunks():
            st = chunk_fwd(params, ub, us, sel, e_ns, rg, arm)
            st_np = [np.asarray(a, dtype=np.float64) for a in st]
            if tot is None:
                tot = st_np
            else:
                for k in range(len(tot)):
                    tot[k] += st_np[k]
        tot_jnp = tuple(jnp.asarray(a, dtype=jnp.float32) for a in tot)  # type: ignore[arg-type]
        loss_val, met, g_sums, g_p = outer_loss_and_grad(tot_jnp, params)
        loss_f = float(loss_val)

        # Pass 2: exact backward VJP accumulation across all 10 blocks
        g_tot = g_p
        for ub, us, sel, e_ns, rg, arm in _iter_subchunks():
            g_c = chunk_vjp(params, ub, us, sel, e_ns, rg, arm, g_sums)
            g_tot = jax.tree_util.tree_map(lambda a, b: a + b, g_tot, g_c)

        # Mild gradient clipping for stability
        gnorm = float(
            jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_tot)) + 1e-12)
        )
        if gnorm > 5.0:
            scale_g = 5.0 / gnorm
            g_tot = jax.tree_util.tree_map(lambda x, s=scale_g: x * s, g_tot)

        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        c1 = 1.0 - b1**step
        c2 = 1.0 - b2**step
        m_opt = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_opt, g_tot)
        v_opt = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * g * g, v_opt, g_tot)
        m_hat = jax.tree_util.tree_map(lambda m, d=c1: m / d, m_opt)
        v_hat = jax.tree_util.tree_map(lambda v, d=c2: v / d, v_opt)
        params = jax.tree_util.tree_map(
            lambda p, mh, vh, eta=lr_t: p - eta * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat
        )

        if loss_f < best_loss:
            best_loss = loss_f
            best_params = params
            best_met = {k: float(v) for k, v in met.items()}

        if step == 1 or step % 10 == 0 or step == steps:
            rec = {
                "step": step,
                "loss": loss_f,
                "m_1e3": float(met["m"]) * 1e3,
                "shear_info": float(met["shear_info"]),
                "R_shear": float(met["R_shear"]),
                "R_sel": float(met["R_sel"]),
            }
            history.append(rec)
            print(
                f"[direct:{name}] step {step:3d}/{steps}: loss={loss_f:.5f}, "
                f"I={rec['shear_info']/1e6:.3f}M, m={rec['m_1e3']:+.2f}e-3, "
                f"R_sh={rec['R_shear']:.4f}, R_sel={rec['R_sel']:+.4f}",
                flush=True,
            )

    np_params = jax.tree_util.tree_map(np.asarray, best_params)
    return DirectWeightModel(
        name=name,
        feature_set=feature_set,
        family=family,
        mean=mean,
        scale=scale,
        clip_c=clip_c,
        params=np_params,
        metadata={
            "lambda_m": float(lambda_m),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "lr": float(lr),
            "best_train_metrics": best_met,
            "history": history,
        },
    )
