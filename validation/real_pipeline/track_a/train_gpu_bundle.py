"""GPU training bundle for Track A Rungs 3, 4, and 5 on Narval A100.

Supports ``--stage gpu`` (trains Rung 3, Rung 5, and Rung 4's 5-layer
``TransferModel`` on A100 GPU, skipping existing ``.npz`` checkpoints) and
``--stage emu-opt`` (runs ``selection.selected_sample`` L-BFGS-B optimization
and val/test predictions in a venv with ``ducc0``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.observe import transfer

from ..schema import H_MCAL
from .direct_weights import (
    DirectWeightModel,
    _chunk_sufficient_stats,
    _feature_slice_spec,
    _init_params,
    _l2_penalty,
    metrics_from_sufficient_stats,
)
from .emulator_weights import (
    _pack_quad_phi,
    fit_transfer_emulator,
    optimize_weight_through_emulator,
    predict_emulator_metrics,
)
from .score_estimator import (
    ESCORE_KNOTS,
    ConditionalScoreModel,
    _chunk_score_stats,
    _init_score_mlp,
    score_metrics_from_stats,
)


def load_padded_gpu_dataset(shard_paths: Sequence[Path], chunk_rows: int = 1_000_000):
    """Load all 10 block shards once and reshape into ``(n_chunks, chunk_rows, ...)`` on device."""
    t0 = time.time()
    xb_l, xs_l, sel_l, eall_l, arm_l = [], [], [], [], []
    for p in shard_paths:
        z = np.load(p)
        xb_l.append(z["x_branch"])
        xs_l.append(z["x_static"])
        sel_l.append(z["sel"].astype(np.uint8))
        eall_l.append(z["e_all"])
        arm_l.append(z["arm"])
    xb = np.concatenate(xb_l, axis=0)
    xs = np.concatenate(xs_l, axis=0)
    sel = np.concatenate(sel_l, axis=0)
    eall = np.concatenate(eall_l, axis=0)
    arm = np.concatenate(arm_l, axis=0)
    n_tot = len(arm)
    n_chunks = (n_tot + chunk_rows - 1) // chunk_rows
    pad = n_chunks * chunk_rows - n_tot

    def _pad_chunk(a: np.ndarray, fill: float = 0):
        if pad:
            p_arr = np.full((pad, *a.shape[1:]), fill, dtype=a.dtype)
            a = np.concatenate([a, p_arr], axis=0)
        return a.reshape(n_chunks, chunk_rows, *a.shape[1:])

    ds = {
        "x_branch": jax.device_put(_pad_chunk(xb, 0)),
        "x_static": jax.device_put(_pad_chunk(xs, 0)),
        "sel": jax.device_put(_pad_chunk(sel, 0)),
        "e_all": jax.device_put(_pad_chunk(eall, 0)),
        "arm": jax.device_put(_pad_chunk(arm, 0)),
        "n_tot": n_tot,
        "n_chunks": n_chunks,
    }
    print(
        f"[gpu-data] Loaded {n_tot:,} rows into {n_chunks} x {chunk_rows:,} GPU chunks "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return ds


def _fs_stats_from_gpu(ds: dict[str, Any], feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    b_idx, s_idx = _feature_slice_spec(feature_set)
    xb = np.asarray(ds["x_branch"]).reshape(-1, 5, 7)
    xs = np.asarray(ds["x_static"]).reshape(-1, 27)
    sel0 = np.asarray(ds["sel"]).reshape(-1, 5)[:, 0] > 0
    parts = []
    if len(b_idx):
        parts.append(xb[sel0, 0, :][:, b_idx].astype(np.float64))
    if len(s_idx):
        parts.append(xs[sel0, :][:, s_idx].astype(np.float64))
    x = np.hstack(parts)
    mean = x.mean(axis=0).astype(np.float32)
    std = np.maximum(x.std(axis=0), 1e-3).astype(np.float32)
    return mean, std


def train_direct_gpu(
    ds: dict[str, Any],
    *,
    name: str,
    feature_set: str,
    family: str = "mlp",
    lambda_m: float = 0.0,
    weight_decay: float = 2e-4,
    hidden: Sequence[int] = (32, 16),
    clip_c: float = 4.0,
    steps: int = 120,
    lr: float = 0.03,
    seed: int = 0,
) -> DirectWeightModel:
    """Fast GPU-resident exact full-dataset direct weight training via ``jax.lax.scan``."""
    b_idx, s_idx = _feature_slice_spec(feature_set)
    mean, scale = _fs_stats_from_gpu(ds, feature_set)
    nb = len(b_idx)
    d = nb + len(s_idx)
    params = _init_params(family, d, hidden=hidden, seed=seed)

    b_idx_j = jnp.asarray(b_idx, dtype=jnp.int32)
    s_idx_j = jnp.asarray(s_idx, dtype=jnp.int32)
    mean_b = jnp.asarray(mean[:nb], dtype=jnp.float32)
    scale_b = jnp.asarray(scale[:nb], dtype=jnp.float32)
    mean_s = jnp.asarray(mean[nb:], dtype=jnp.float32)
    scale_s = jnp.asarray(scale[nb:], dtype=jnp.float32)
    has_s = len(s_idx) > 0
    inv_2h = jnp.float32(1.0 / (2.0 * H_MCAL))
    data_tuple = (ds["x_branch"], ds["x_static"], ds["sel"], ds["e_all"], ds["arm"])

    @jax.checkpoint
    def _chunk_fn(p, xb_c, xs_c, sel_c, eall_c, arm_c):
        ub = (xb_c[:, :, b_idx_j].astype(jnp.float32) - mean_b) / scale_b
        us = (xs_c[:, s_idx_j].astype(jnp.float32) - mean_s) / scale_s if has_s else None
        e_ns = eall_c[:, 0, :]
        rg = jnp.stack(
            [
                (eall_c[:, 1, 0] - eall_c[:, 2, 0]) * inv_2h,
                (eall_c[:, 3, 0] - eall_c[:, 4, 0]) * inv_2h,
                (eall_c[:, 1, 1] - eall_c[:, 2, 1]) * inv_2h,
                (eall_c[:, 3, 1] - eall_c[:, 4, 1]) * inv_2h,
            ],
            axis=-1,
        )
        rg = jnp.where(jnp.isfinite(rg), rg, 0.0)
        return _chunk_sufficient_stats(
            p,
            ub,
            us,
            sel_c.astype(jnp.float32),
            e_ns,
            rg,
            arm_c.astype(jnp.int32),
            family=family,
            clip_c=clip_c,
        )

    @jax.jit
    def loss_and_grad(p, lam_m, data_t):
        init_carry = (
            jnp.zeros((4, 5), jnp.float32),
            jnp.zeros((4,), jnp.float32),
            jnp.zeros((4, 5, 2), jnp.float32),
            jnp.zeros((4, 4), jnp.float32),
            jnp.zeros((4, 2), jnp.float32),
            jnp.zeros((4,), jnp.float32),
        )

        def _obj(pp):
            def _body(carry, chunk):
                xb_c, xs_c, sel_c, eall_c, arm_c = chunk
                st = _chunk_fn(pp, xb_c, xs_c, sel_c, eall_c, arm_c)
                return tuple(a + b for a, b in zip(carry, st)), None

            tot, _ = jax.lax.scan(_body, init_carry, data_t)
            met = metrics_from_sufficient_stats(tot)
            loss = (
                -jnp.log(jnp.maximum(met["shear_info"], 1.0))
                + lam_m * (met["m"] ** 2)
                + weight_decay * _l2_penalty(pp, family)
            )
            return loss, met

        return jax.value_and_grad(_obj, has_aux=True)(p)

    m_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    v_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_loss = float("inf")
    best_params = params
    best_met: dict[str, float] = {}
    history: list[dict[str, float]] = []
    lam_j = jnp.float32(lambda_m)

    for step in range(1, steps + 1):
        (loss_val, met), g_tot = loss_and_grad(params, lam_j, data_tuple)
        loss_f = float(loss_val)
        gnorm = float(
            jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_tot)) + 1e-12)
        )
        if gnorm > 5.0:
            sc = 5.0 / gnorm
            g_tot = jax.tree_util.tree_map(lambda x, s=sc: x * s, g_tot)

        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        c1, c2 = 1.0 - b1**step, 1.0 - b2**step
        m_opt = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_opt, g_tot)
        v_opt = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * g * g, v_opt, g_tot)
        m_hat = jax.tree_util.tree_map(lambda m, d_c=c1: m / d_c, m_opt)
        v_hat = jax.tree_util.tree_map(lambda v, d_c=c2: v / d_c, v_opt)
        params = jax.tree_util.tree_map(
            lambda p, mh, vh, eta=lr_t: p - eta * mh / (jnp.sqrt(vh) + eps),
            params,
            m_hat,
            v_hat,
        )

        if loss_f < best_loss:
            best_loss = loss_f
            best_params = params
            best_met = {k: float(v) for k, v in met.items()}

        if step == 1 or step % 20 == 0 or step == steps:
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

    return DirectWeightModel(
        name=name,
        feature_set=feature_set,
        family=family,
        mean=mean,
        scale=scale,
        clip_c=clip_c,
        params=jax.tree_util.tree_map(np.asarray, best_params),
        metadata={
            "lambda_m": float(lambda_m),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "lr": float(lr),
            "best_train_metrics": best_met,
            "history": history,
        },
    )


def train_score_gpu(
    ds: dict[str, Any],
    *,
    name: str,
    feature_set: str,
    lambda_m: float = 0.0,
    weight_decay: float = 2e-4,
    smooth_knots: float = 1e-3,
    hidden: Sequence[int] = (32, 16),
    steps: int = 140,
    lr: float = 0.02,
    seed: int = 0,
) -> ConditionalScoreModel:
    """Fast GPU-resident exact full-dataset conditional radial score training via ``jax.lax.scan``."""
    b_idx, s_idx = _feature_slice_spec(feature_set)
    mean, scale = _fs_stats_from_gpu(ds, feature_set)
    nb = len(b_idx)
    d = nb + len(s_idx)
    knots = jnp.asarray(ESCORE_KNOTS, dtype=jnp.float32)
    params = _init_score_mlp(d, len(ESCORE_KNOTS), hidden=hidden, seed=seed)

    b_idx_j = jnp.asarray(b_idx, dtype=jnp.int32)
    s_idx_j = jnp.asarray(s_idx, dtype=jnp.int32)
    mean_b = jnp.asarray(mean[:nb], dtype=jnp.float32)
    scale_b = jnp.asarray(scale[:nb], dtype=jnp.float32)
    mean_s = jnp.asarray(mean[nb:], dtype=jnp.float32)
    scale_s = jnp.asarray(scale[nb:], dtype=jnp.float32)
    has_s = len(s_idx) > 0
    data_tuple = (ds["x_branch"], ds["x_static"], ds["sel"], ds["e_all"], ds["arm"])

    @jax.checkpoint
    def _chunk_fn(p, xb_c, xs_c, sel_c, eall_c, arm_c):
        ub = (xb_c[:, :, b_idx_j].astype(jnp.float32) - mean_b) / scale_b
        us = (xs_c[:, s_idx_j].astype(jnp.float32) - mean_s) / scale_s if has_s else None
        return _chunk_score_stats(
            p,
            ub,
            us,
            sel_c.astype(jnp.float32),
            eall_c,
            arm_c.astype(jnp.int32),
            knots,
        )

    @jax.jit
    def loss_and_grad(p, lam_m, data_t):
        init_carry = (
            jnp.zeros((4, 5), jnp.float32),
            jnp.zeros((4, 5, 2), jnp.float32),
            jnp.zeros((4, 2), jnp.float32),
            jnp.zeros((4,), jnp.float32),
            jnp.zeros((4,), jnp.float32),
        )

        def _obj(pp):
            def _body(carry, chunk):
                xb_c, xs_c, sel_c, eall_c, arm_c = chunk
                st = _chunk_fn(pp, xb_c, xs_c, sel_c, eall_c, arm_c)
                return tuple(a + b for a, b in zip(carry, st)), None

            tot, _ = jax.lax.scan(_body, init_carry, data_t)
            met = score_metrics_from_stats(tot)
            scale_reg = 0.01 * (met["R_total"] - 1.0) ** 2
            wd = weight_decay * sum(jnp.sum(w * w) for w, _ in pp)
            w_last, b_last = pp[-1]
            knot_reg = smooth_knots * (
                jnp.sum(jnp.diff(b_last) ** 2) + jnp.sum(jnp.diff(w_last, axis=-1) ** 2)
            )
            loss = (
                -jnp.log(jnp.maximum(met["shear_info"], 1.0))
                + lam_m * (met["m"] ** 2)
                + scale_reg
                + wd
                + knot_reg
            )
            return loss, met

        return jax.value_and_grad(_obj, has_aux=True)(p)

    m_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    v_opt = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_loss = float("inf")
    best_params = params
    best_met: dict[str, float] = {}
    history: list[dict[str, float]] = []
    lam_j = jnp.float32(lambda_m)

    for step in range(1, steps + 1):
        (loss_val, met), g_tot = loss_and_grad(params, lam_j, data_tuple)
        loss_f = float(loss_val)
        gnorm = float(
            jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g_tot)) + 1e-12)
        )
        if gnorm > 5.0:
            sc = 5.0 / gnorm
            g_tot = jax.tree_util.tree_map(lambda x, s=sc: x * s, g_tot)

        lr_t = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        c1, c2 = 1.0 - b1**step, 1.0 - b2**step
        m_opt = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_opt, g_tot)
        v_opt = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * g * g, v_opt, g_tot)
        m_hat = jax.tree_util.tree_map(lambda m, d_c=c1: m / d_c, m_opt)
        v_hat = jax.tree_util.tree_map(lambda v, d_c=c2: v / d_c, v_opt)
        params = jax.tree_util.tree_map(
            lambda p, mh, vh, eta=lr_t: p - eta * mh / (jnp.sqrt(vh) + eps),
            params,
            m_hat,
            v_hat,
        )

        if loss_f < best_loss:
            best_loss = loss_f
            best_params = params
            best_met = {k_m: float(v_m) for k_m, v_m in met.items()}

        if step == 1 or step % 20 == 0 or step == steps:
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
    return ConditionalScoreModel(
        name=name,
        feature_set=feature_set,
        mean=mean,
        scale=scale,
        knots=ESCORE_KNOTS.copy(),
        r_norm=r_norm,
        params=[(np.asarray(w), np.asarray(b)) for w, b in best_params],
        metadata={
            "lambda_m": float(lambda_m),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "lr": float(lr),
            "best_train_metrics": best_met,
            "history": history,
        },
    )


def run_gpu_stage(data_dir: Path, out_dir: Path) -> None:
    """Train Rung 3, Rung 5, and Rung 4's TransferModel on GPU."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[gpu-stage] JAX devices: {jax.devices()}", flush=True)
    t0 = time.time()

    shard_paths = sorted((data_dir / "train_blocks").glob("block_*.npz"))
    assert len(shard_paths) == 10, f"Expected 10 train block shards, found {len(shard_paths)}"
    ds = load_padded_gpu_dataset(shard_paths, chunk_rows=1_000_000)

    direct_specs = [
        ("direct_ngmix_3d_quad", "ngmix_3d", "quad", 0.0, 1e-4, 120, 0.06),
        ("direct_ngmix_no_err_mlp", "ngmix_no_err", "mlp", 0.0, 2e-4, 120, 0.03),
        ("direct_ngmix_branch_mlp", "ngmix_branch", "mlp", 0.0, 2e-4, 140, 0.03),
        ("direct_ngmix_branch_mlp_mpen100", "ngmix_branch", "mlp", 100.0, 2e-4, 140, 0.03),
        ("direct_ngmix_branch_mlp_mpen500", "ngmix_branch", "mlp", 500.0, 2e-4, 140, 0.03),
        ("direct_ngmix_branch_mlp_mpen2000", "ngmix_branch", "mlp", 2000.0, 2e-4, 140, 0.03),
        ("direct_all_obs_noneigh_mlp", "all_obs_noneigh", "mlp", 0.0, 3e-4, 140, 0.03),
        ("direct_all_obs_noneigh_mlp_mpen500", "all_obs_noneigh", "mlp", 500.0, 3e-4, 140, 0.03),
        ("direct_all_obs_mlp", "all_obs", "mlp", 0.0, 3e-4, 140, 0.03),
        ("direct_all_obs_mlp_mpen500", "all_obs", "mlp", 500.0, 3e-4, 140, 0.03),
    ]
    for name, fs, fam, lm, wd, steps, lr in direct_specs:
        out_p = out_dir / f"{name}.npz"
        if out_p.exists():
            print(f"[skip] {out_p.name} exists", flush=True)
            continue
        t1 = time.time()
        print(f"\n=== Training {name} ({fs}, {fam}, lambda_m={lm}) ===", flush=True)
        mdl = train_direct_gpu(
            ds,
            name=name,
            feature_set=fs,
            family=fam,
            lambda_m=lm,
            weight_decay=wd,
            steps=steps,
            lr=lr,
        )
        mdl.save(out_p)
        print(f"Saved {out_p.name} in {time.time() - t1:.1f}s", flush=True)

    score_specs = [
        ("score_snr_size", "snr_size", 0.0, 1e-4, 140, 0.02),
        ("score_ngmix_no_err", "ngmix_no_err", 0.0, 2e-4, 140, 0.02),
        ("score_ngmix_branch", "ngmix_branch", 0.0, 2e-4, 160, 0.02),
        ("score_ngmix_branch_mpen500", "ngmix_branch", 500.0, 2e-4, 160, 0.02),
        ("score_all_obs_noneigh", "all_obs_noneigh", 0.0, 3e-4, 160, 0.02),
        ("score_all_obs_noneigh_mpen500", "all_obs_noneigh", 500.0, 3e-4, 160, 0.02),
        ("score_all_obs", "all_obs", 0.0, 3e-4, 160, 0.02),
        ("score_all_obs_mpen500", "all_obs", 500.0, 3e-4, 160, 0.02),
    ]
    for name, fs, lm, wd, steps, lr in score_specs:
        out_p = out_dir / f"{name}.npz"
        if out_p.exists():
            print(f"[skip] {out_p.name} exists", flush=True)
            continue
        t1 = time.time()
        print(f"\n=== Training {name} ({fs}, lambda_m={lm}) ===", flush=True)
        smdl = train_score_gpu(
            ds,
            name=name,
            feature_set=fs,
            lambda_m=lm,
            weight_decay=wd,
            steps=steps,
            lr=lr,
        )
        smdl.save(out_p)
        print(f"Saved {out_p.name} in {time.time() - t1:.1f}s", flush=True)

    del ds

    # Rung 4 TransferModel fitting on GPU
    tm_path = out_dir / "transfer_model.npz"
    if not tm_path.exists():
        print("\n=== Fitting Rung 4 TransferModel on train blocks ===", flush=True)
        t_emu = time.time()
        emu_tr = dict(np.load(data_dir / "emu_train.npz"))
        tmodel = fit_transfer_emulator(
            emu_tr,
            seed=42,
            steps_det=12_000,
            steps_meas=25_000,
            steps_shapes=12_000,
            steps_resp=15_000,
            steps_coup=15_000,
        )
        transfer.save(tmodel, tm_path)
        print(f"Saved transfer_model.npz in {time.time() - t_emu:.1f}s", flush=True)

    print(f"\n[gpu-stage] ALL DONE in {time.time() - t0:.1f}s", flush=True)


def run_emu_opt_stage(data_dir: Path, out_dir: Path) -> None:
    """Optimize the 9-param quadratic ngmix_3d weight through ``selected_sample`` in float64."""
    jax.config.update("jax_enable_x64", True)
    t0 = time.time()
    print(f"[emu-opt] JAX devices: {jax.devices()} (x64 enabled)", flush=True)
    tmodel = transfer.load(out_dir / "transfer_model.npz")
    d3 = DirectWeightModel.load(out_dir / "direct_ngmix_3d_quad.npz")
    mean_3d, scale_3d = d3.mean, d3.scale

    emu_tr = dict(np.load(data_dir / "emu_train.npz"))
    emu_va = dict(np.load(data_dir / "emu_val.npz"))
    emu_te = dict(np.load(data_dir / "emu_test.npz"))

    rng = np.random.default_rng(123)
    n_tr_emu = len(emu_tr["detected"])
    opt_idx = np.sort(rng.choice(n_tr_emu, size=min(60_000, n_tr_emu), replace=False))
    emu_tr_opt = {k: v[opt_idx] for k, v in emu_tr.items()}
    va_idx = np.sort(rng.choice(len(emu_va["detected"]), size=min(80_000, len(emu_va["detected"])), replace=False))
    te_idx = np.sort(rng.choice(len(emu_te["detected"]), size=min(80_000, len(emu_te["detected"])), replace=False))
    emu_va_sub = {k: v[va_idx] for k, v in emu_va.items()}
    emu_te_sub = {k: v[te_idx] for k, v in emu_te.items()}

    emu_wmodel, emu_opt_info = optimize_weight_through_emulator(
        tmodel,
        emu_tr_opt,
        mean_3d,
        scale_3d,
        name="emu_ngmix_3d_quad",
        clip_c=4.0,
        weight_decay=1e-4,
        maxiter=80,
    )
    emu_wmodel.save(out_dir / "emu_ngmix_3d_quad.npz")

    phi_zero = np.zeros(9, dtype=np.float64)
    phi_emu = np.asarray(emu_opt_info["phi_opt"], dtype=np.float64)
    phi_dir = _pack_quad_phi(d3.params["alpha"], d3.params["B"]).astype(np.float64)

    emu_preds = {}
    for split_name, ds_s in (("val", emu_va_sub), ("test", emu_te_sub)):
        emu_preds[split_name] = {
            "uniform": predict_emulator_metrics(tmodel, ds_s, phi_zero, mean_3d, scale_3d),
            "emu_ngmix_3d_quad": predict_emulator_metrics(tmodel, ds_s, phi_emu, mean_3d, scale_3d),
            "direct_ngmix_3d_quad": predict_emulator_metrics(
                tmodel, ds_s, phi_dir, mean_3d, scale_3d
            ),
        }
    (out_dir / "emu_predictions.json").write_text(json.dumps(emu_preds, indent=2) + "\n")
    print(f"[emu-opt] ALL DONE in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("gpu", "emu-opt", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("gpu", "all"):
        run_gpu_stage(args.data_dir, args.out_dir)
    if args.stage in ("emu-opt", "all"):
        run_emu_opt_stage(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
