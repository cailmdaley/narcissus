"""Rung 5: Learned conditional radial score estimator generalizing ``e_score``.

Generalizes ``e_score`` (which fits 13 radial hat coefficients per discrete
``(S/N, size)`` cell) to a continuous conditional score function

    psi_theta(e, x) = e * sum_k a_{theta, k}(x) * phi_k(|e|)

where ``phi_k(|e|)`` are the 13 piecewise-linear hat basis functions on
``ESCORE_KNOTS`` and ``a_theta(x)`` is a small smooth SiLU MLP of allowlisted
observables ``x``. Trained directly by exact chunk-accumulated VJP through the
referee's 4-arm x 5-branch scalar-trace transformed-ellipticity estimator.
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

from ..baselines import ESCORE_KNOTS
from ..schema import G_IN, H_MCAL
from ..scorer import metacal_select, preselect_mask
from .direct_weights import _feature_slice_spec, compute_feature_stats
from .features import extract_features, required_columns_for


def _hat_weights_jax(r: jax.Array, knots: jax.Array) -> jax.Array:
    """Piecewise-linear hat basis values ``phi_k(r)``, shape ``(..., K)``."""
    k = knots.shape[0]
    rc = jnp.clip(r, knots[0], knots[-1] - 1e-6)
    j = jnp.clip(jnp.searchsorted(knots, rc, side="right") - 1, 0, k - 2)
    t = (rc - knots[j]) / (knots[j + 1] - knots[j])
    oh0 = jax.nn.one_hot(j, k, dtype=r.dtype)
    oh1 = jax.nn.one_hot(j + 1, k, dtype=r.dtype)
    return oh0 * (1.0 - t)[..., None] + oh1 * t[..., None]


def _hat_weights_np(r: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """NumPy piecewise-linear hat basis values ``phi_k(r)``, shape ``(..., K)``."""
    k = len(knots)
    rc = np.clip(r, knots[0], knots[-1] - 1e-6)
    j = np.clip(np.searchsorted(knots, rc, side="right") - 1, 0, k - 2)
    t = (rc - knots[j]) / (knots[j + 1] - knots[j])
    out = np.zeros(r.shape + (k,), dtype=np.float64)
    idx = np.arange(r.size)
    flat = out.reshape(-1, k)
    jf = j.ravel()
    tf = t.ravel()
    flat[idx, jf] = 1.0 - tf
    flat[idx, jf + 1] = tf
    return out


def _eval_mlp_knots(params: list[tuple[jax.Array, jax.Array]], u: jax.Array) -> jax.Array:
    h = u
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w_last, b_last = params[-1]
    return h @ w_last + b_last


def _init_score_mlp(d: int, k: int, hidden: Sequence[int] = (32, 16), seed: int = 0):
    key = jax.random.PRNGKey(seed)
    sizes = (d, *hidden, k)
    keys = jax.random.split(key, len(sizes) - 1)
    params = []
    for i, (ky, m, n) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        if i == len(sizes) - 2:
            # Initialize near constant W(|e|, x) = 1 (standard unweighted ellipticity)
            params.append(
                (jax.random.normal(ky, (m, n), jnp.float32) * 0.02, jnp.ones((n,), jnp.float32))
            )
        else:
            params.append(
                (
                    jax.random.normal(ky, (m, n), jnp.float32) * math.sqrt(1.0 / m),
                    jnp.zeros((n,), jnp.float32),
                )
            )
    return params


def _chunk_score_stats(
    params: list[tuple[jax.Array, jax.Array]],
    u_b: jax.Array,  # (N, 5, D_b)
    u_s: jax.Array | None,  # (N, D_s)
    sel: jax.Array,  # (N, 5) float32 0/1
    e_all: jax.Array,  # (N, 5, 2) float32
    arm: jax.Array,  # (N,) int32 0..3
    knots: jax.Array,  # (K,)
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact 4-arm sufficient statistics for ``w = 1`` on selected rows, ``e_hat = e * W(|e|, x)``."""
    if u_s is not None and u_s.shape[-1] > 0:
        u_s_exp = jnp.broadcast_to(u_s[:, None, :], (u_b.shape[0], 5, u_s.shape[-1]))
        u_all = jnp.concatenate([u_b, u_s_exp], axis=-1)
    else:
        u_all = u_b

    a_all = _eval_mlp_knots(params, u_all)  # (N, 5, K)
    r_all = jnp.sqrt(jnp.sum(e_all * e_all, axis=-1) + 1e-12)  # (N, 5)
    phi_all = _hat_weights_jax(r_all, knots)  # (N, 5, K)
    rad_w = jnp.sum(a_all * phi_all, axis=-1)  # (N, 5)
    psi_all = e_all * rad_w[..., None] * sel[..., None]  # (N, 5, 2)

    w_sum = jax.ops.segment_sum(sel, arm, num_segments=4)  # (4, 5)
    e_own_0 = jax.ops.segment_sum(psi_all[:, :, 0], arm, num_segments=4)  # (4, 5)
    e_own_1 = jax.ops.segment_sum(psi_all[:, :, 1], arm, num_segments=4)  # (4, 5)
    e_own_sum = jnp.stack([e_own_0, e_own_1], axis=-1)  # (4, 5, 2)

    psi0 = psi_all[:, 0, :]  # (N, 2)
    psi0_sq = 0.5 * (psi0[:, 0] ** 2 + psi0[:, 1] ** 2) * sel[:, 0]
    w2_e_sum = jax.ops.segment_sum(psi0, arm, num_segments=4)  # (4, 2)
    w2_e2_sum = jax.ops.segment_sum(psi0_sq, arm, num_segments=4)  # (4,)
    return w_sum, e_own_sum, w2_e_sum, w2_e2_sum, w_sum[:, 0]


def score_metrics_from_stats(
    sums: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> dict[str, jax.Array]:
    """Exact differentiable replica of ``scorer._metrics_from_sums(..., transformed=True)``."""
    w_sum, e_own_sum, w2_e_sum, w2_e2_sum, w2_sum = sums
    m_own = e_own_sum / jnp.maximum(w_sum[:, :, None], 1e-30)  # (4, 5, 2)
    r11 = (m_own[:, 1, 0] - m_own[:, 2, 0]) / (2.0 * H_MCAL)
    r22 = (m_own[:, 3, 1] - m_own[:, 4, 1]) / (2.0 * H_MCAL)
    r_iso = 0.5 * (r11 + r22)  # (4,)
    g_hat = m_own[:, 0, :] / jnp.where(jnp.abs(r_iso) > 1e-12, r_iso, 1e-12)[:, None]

    m1 = (g_hat[0, 0] - g_hat[1, 0]) / (2.0 * G_IN) - 1.0
    m2 = (g_hat[2, 1] - g_hat[3, 1]) / (2.0 * G_IN) - 1.0
    m_val = 0.5 * (m1 + m2)

    w0 = w_sum[:, 0]
    neff = (w0 * w0) / jnp.maximum(w2_sum, 1e-30)
    mean_e = m_own[:, 0, :]
    var_e = (
        w2_e2_sum
        - (w2_e_sum[:, 0] * mean_e[:, 0] + w2_e_sum[:, 1] * mean_e[:, 1])
        + 0.5 * w2_sum * (mean_e[:, 0] ** 2 + mean_e[:, 1] ** 2)
    ) / jnp.maximum(w2_sum, 1e-30)
    var_e = jnp.maximum(var_e, 1e-12)
    sig_g = jnp.sqrt(var_e) / jnp.maximum(jnp.abs(r_iso), 1e-12)
    info = jnp.mean(neff / (sig_g * sig_g))
    return {
        "m": m_val,
        "R_total": jnp.mean(r_iso),
        "n_eff": jnp.mean(neff),
        "sigma_e": jnp.mean(jnp.sqrt(var_e)),
        "shear_info": info,
    }


@dataclass
class ConditionalScoreModel:
    """Serialized continuous conditional radial score estimator ``psi(e, x) = e * W(|e|, x)``."""

    name: str
    feature_set: str
    mean: np.ndarray
    scale: np.ndarray
    knots: np.ndarray
    r_norm: float  # constant positive normalization so R_total ~ 1
    params: list[tuple[np.ndarray, np.ndarray]]
    metadata: dict[str, Any]

    def eval_radial_weight(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        u = (np.asarray(x, dtype=np.float64) - self.mean.astype(np.float64)) / self.scale.astype(
            np.float64
        )
        h = u
        for w, b in self.params[:-1]:
            z = h @ w.astype(np.float64) + b.astype(np.float64)
            h = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        w_last, b_last = self.params[-1]
        a = h @ w_last.astype(np.float64) + b_last.astype(np.float64)
        phi = _hat_weights_np(np.asarray(r, dtype=np.float64), self.knots)
        return np.sum(a * phi, axis=-1) / max(self.r_norm, 1e-6)

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {
            "mean": np.asarray(self.mean, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
            "knots": np.asarray(self.knots, dtype=np.float64),
        }
        for i, (w, b) in enumerate(self.params):
            arrays[f"w_{i}"] = np.asarray(w, dtype=np.float32)
            arrays[f"b_{i}"] = np.asarray(b, dtype=np.float32)
        meta = {
            "name": self.name,
            "feature_set": self.feature_set,
            "r_norm": float(self.r_norm),
            "n_layers": len(self.params),
            "metadata": self.metadata,
        }
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: Path) -> ConditionalScoreModel:
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        params = [(data[f"w_{i}"], data[f"b_{i}"]) for i in range(meta["n_layers"])]
        return cls(
            name=meta["name"],
            feature_set=meta["feature_set"],
            mean=data["mean"],
            scale=data["scale"],
            knots=data["knots"],
            r_norm=float(meta["r_norm"]),
            params=params,
            metadata=meta.get("metadata", {}),
        )


def make_conditional_score_candidate(
    model: ConditionalScoreModel,
    *,
    name: str | None = None,
    sky_mask: str = "mask4",
):
    """Build a referee-compatible ``(w, e_hat)`` candidate from a ``ConditionalScoreModel``."""
    cname = name or model.name

    def candidate(obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        n = len(sel)
        w = np.zeros(n, dtype=np.float64)
        e_hat = np.zeros((2, n), dtype=np.float64)
        if np.any(sel):
            g1 = obs["g1"][sel].astype(np.float64)
            g2 = obs["g2"][sel].astype(np.float64)
            x = extract_features(obs, model.feature_set, mask=sel)
            rad_w = model.eval_radial_weight(np.hypot(g1, g2), x)
            w[sel] = 1.0
            e_hat[0, sel] = g1 * rad_w
            e_hat[1, sel] = g2 * rad_w
        return w, e_hat

    candidate.name = cname  # type: ignore[attr-defined]
    candidate.required_columns = required_columns_for(model.feature_set)  # type: ignore[attr-defined]
    candidate.params = {  # type: ignore[attr-defined]
        "name": cname,
        "feature_set": model.feature_set,
        "r_norm": float(model.r_norm),
    }
    return candidate


def train_conditional_score(
    shard_paths: Sequence[Path],
    *,
    name: str,
    feature_set: str,
    lambda_m: float = 0.0,
    weight_decay: float = 1e-4,
    smooth_knots: float = 1e-3,
    hidden: Sequence[int] = (32, 16),
    steps: int = 100,
    lr: float = 0.02,
    sub_batch_rows: int = 300_000,
    seed: int = 0,
    preload: bool = False,
) -> ConditionalScoreModel:
    """Train a continuous conditional radial score model over all training shards via exact VJP."""
    b_idx, s_idx = _feature_slice_spec(feature_set)
    mean, scale = compute_feature_stats(shard_paths, feature_set)
    d = len(b_idx) + len(s_idx)
    knots = jnp.asarray(ESCORE_KNOTS, dtype=jnp.float32)
    k = len(ESCORE_KNOTS)
    params = _init_score_mlp(d, k, hidden=hidden, seed=seed)

    @jax.jit
    def chunk_fwd(p, ub, us, sel, e_all, arm):
        return _chunk_score_stats(p, ub, us, sel, e_all, arm, knots)

    @jax.jit
    def chunk_vjp(p, ub, us, sel, e_all, arm, cotangents):
        _, vjp_fn = jax.vjp(
            lambda pp: _chunk_score_stats(pp, ub, us, sel, e_all, arm, knots), p
        )
        return vjp_fn(cotangents)[0]

    @jax.jit
    def outer_loss_and_grad(tot_sums, p):
        def _loss(s, pp):
            met = score_metrics_from_stats(s)
            # Keep overall scale pinned near R_total ~ 1 so weight decay acts evenly
            scale_reg = 0.01 * (met["R_total"] - 1.0) ** 2
            wd = weight_decay * sum(jnp.sum(w * w) for w, _ in pp)
            # Smoothness across adjacent radial knots in the final bias & weights
            w_last, b_last = pp[-1]
            knot_reg = smooth_knots * (
                jnp.sum(jnp.diff(b_last) ** 2) + jnp.sum(jnp.diff(w_last, axis=-1) ** 2)
            )
            loss = (
                -jnp.log(jnp.maximum(met["shear_info"], 1.0))
                + lambda_m * (met["m"] ** 2)
                + scale_reg
                + wd
                + knot_reg
            )
            return loss, met

        (loss, met), (g_sums, g_p) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(
            tot_sums, p
        )
        return loss, met, g_sums, g_p

    def _load(p: Path):
        z = np.load(p)
        nb = len(b_idx)
        ub = (z["x_branch"][:, :, b_idx].astype(np.float32) - mean[:nb]) / scale[:nb]
        us = (
            (z["x_static"][:, s_idx].astype(np.float32) - mean[nb:]) / scale[nb:]
            if len(s_idx)
            else None
        )
        return (
            ub,
            us,
            z["sel"].astype(np.float32),
            z["e_all"].astype(np.float32),
            z["arm"].astype(np.int32),
        )

    cached = [_load(p) for p in shard_paths] if preload else None

    def _iter_subchunks():
        for si, p in enumerate(shard_paths):
            ub, us, sel, e_all, arm = cached[si] if cached is not None else _load(p)
            n = len(arm)
            for s in range(0, n, sub_batch_rows):
                e = min(s + sub_batch_rows, n)
                yield (
                    jnp.asarray(ub[s:e]),
                    jnp.asarray(us[s:e]) if us is not None else None,
                    jnp.asarray(sel[s:e]),
                    jnp.asarray(e_all[s:e]),
                    jnp.asarray(arm[s:e]),
                )

    m_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    v_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_loss = float("inf")
    best_params = params
    best_met: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        tot: list[np.ndarray] | None = None
        for ub, us, sel, e_all, arm in _iter_subchunks():
            st = chunk_fwd(params, ub, us, sel, e_all, arm)
            st_np = [np.asarray(a, dtype=np.float64) for a in st]
            if tot is None:
                tot = st_np
            else:
                for idx_k in range(len(tot)):
                    tot[idx_k] += st_np[idx_k]
        tot_jnp = tuple(jnp.asarray(a, dtype=jnp.float32) for a in tot)  # type: ignore[arg-type]
        loss_val, met, g_sums, g_p = outer_loss_and_grad(tot_jnp, params)
        loss_f = float(loss_val)

        g_tot = g_p
        for ub, us, sel, e_all, arm in _iter_subchunks():
            g_c = chunk_vjp(params, ub, us, sel, e_all, arm, g_sums)
            g_tot = jax.tree_util.tree_map(lambda a, b: a + b, g_tot, g_c)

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
            best_met = {k_m: float(v_m) for k_m, v_m in met.items()}

        if step == 1 or step % 10 == 0 or step == steps:
            rec = {
                "step": step,
                "loss": loss_f,
                "m_1e3": float(met["m"]) * 1e3,
                "shear_info": float(met["shear_info"]),
                "R_total": float(met["R_total"]),
            }
            history.append(rec)
            print(
                f"[score:{name}] step {step:3d}/{steps}: loss={loss_f:.5f}, "
                f"I={rec['shear_info']/1e6:.3f}M, m={rec['m_1e3']:+.2f}e-3, "
                f"R_tot={rec['R_total']:.4f}",
                flush=True,
            )

    r_norm = max(abs(best_met.get("R_total", 1.0)), 1e-3)
    np_params = [(np.asarray(w), np.asarray(b)) for w, b in best_params]
    return ConditionalScoreModel(
        name=name,
        feature_set=feature_set,
        mean=mean,
        scale=scale,
        knots=ESCORE_KNOTS.copy(),
        r_norm=r_norm,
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
