"""GPU training bundle for Track A Rungs 3, 4, and 5 on Narval A100.

Reads prebuilt train block shards (``train_blocks/block_*.npz``) and emulator
datasets (``emu_train.npz``, ``emu_val.npz``, ``emu_test.npz``) from
``--data-dir`` and writes all trained model artifacts to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from narcissus.observe import transfer

from .direct_weights import compute_feature_stats, train_direct_weight
from .emulator_weights import (
    _pack_quad_phi,
    fit_transfer_emulator,
    optimize_weight_through_emulator,
    predict_emulator_metrics,
)
from .score_estimator import train_conditional_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[gpu-bundle] JAX devices: {jax.devices()}", flush=True)
    t0 = time.time()

    shard_paths = sorted((args.data_dir / "train_blocks").glob("block_*.npz"))
    assert len(shard_paths) == 10, f"Expected 10 train block shards, found {len(shard_paths)}"

    # ---- Rung 3: Direct differentiable weights ----
    direct_specs = [
        # Exact match to Rung 4 (3D quadratic, 9 params, info-only)
        ("direct_ngmix_3d_quad", "ngmix_3d", "quad", 0.0, 1e-4, 100, 0.06),
        # Per-branch ngmix only (7 features): quad & smooth MLP, info-only & |m|-penalised
        ("direct_ngmix_branch_quad", "ngmix_branch", "quad", 0.0, 1e-4, 100, 0.05),
        ("direct_ngmix_branch_mlp", "ngmix_branch", "mlp", 0.0, 2e-4, 120, 0.03),
        ("direct_ngmix_branch_mlp_mpen100", "ngmix_branch", "mlp", 100.0, 2e-4, 120, 0.03),
        ("direct_ngmix_branch_mlp_mpen500", "ngmix_branch", "mlp", 500.0, 2e-4, 120, 0.03),
        ("direct_ngmix_branch_mlp_mpen2000", "ngmix_branch", "mlp", 2000.0, 2e-4, 120, 0.03),
        # All allowlisted observables (without NEIGH_*/TILE_DET_DENSITY for Balrog comparability)
        ("direct_all_obs_noneigh_mlp", "all_obs_noneigh", "mlp", 0.0, 3e-4, 120, 0.03),
        ("direct_all_obs_noneigh_mlp_mpen500", "all_obs_noneigh", "mlp", 500.0, 3e-4, 120, 0.03),
        # All allowlisted observables (full 34 columns)
        ("direct_all_obs_mlp", "all_obs", "mlp", 0.0, 3e-4, 120, 0.03),
        ("direct_all_obs_mlp_mpen100", "all_obs", "mlp", 100.0, 3e-4, 120, 0.03),
        ("direct_all_obs_mlp_mpen500", "all_obs", "mlp", 500.0, 3e-4, 120, 0.03),
        ("direct_all_obs_mlp_mpen2000", "all_obs", "mlp", 2000.0, 3e-4, 120, 0.03),
    ]

    direct_models = {}
    for name, fs, fam, lm, wd, steps, lr in direct_specs:
        out_p = args.out_dir / f"{name}.npz"
        t1 = time.time()
        print(f"\n=== Training {name} ({fs}, {fam}, lambda_m={lm}) ===", flush=True)
        mdl = train_direct_weight(
            shard_paths,
            name=name,
            feature_set=fs,
            family=fam,
            lambda_m=lm,
            weight_decay=wd,
            steps=steps,
            lr=lr,
            sub_batch_rows=500_000,
            preload=args.preload,
        )
        mdl.save(out_p)
        direct_models[name] = mdl
        print(f"Saved {out_p.name} in {time.time() - t1:.1f}s", flush=True)

    # ---- Rung 4: Emulator in the loop (narcissus.observe.transfer) ----
    print("\n=== Fitting Rung 4 TransferModel on train blocks ===", flush=True)
    t_emu = time.time()
    emu_tr = dict(np.load(args.data_dir / "emu_train.npz"))
    emu_va = dict(np.load(args.data_dir / "emu_val.npz"))
    emu_te = dict(np.load(args.data_dir / "emu_test.npz"))

    tmodel = fit_transfer_emulator(
        emu_tr,
        seed=42,
        steps_det=12_000,
        steps_meas=25_000,
        steps_shapes=12_000,
        steps_resp=15_000,
        steps_coup=15_000,
    )
    transfer.save(tmodel, args.out_dir / "transfer_model.npz")

    # Use exact same (mean, scale) as direct_ngmix_3d_quad for apples-to-apples comparison
    mean_3d, scale_3d = compute_feature_stats(shard_paths, "ngmix_3d")

    # Subsample 120k train galaxies for fast exact-quadrature optimization
    rng = np.random.default_rng(123)
    n_tr_emu = len(emu_tr["detected"])
    opt_idx = np.sort(rng.choice(n_tr_emu, size=min(120_000, n_tr_emu), replace=False))
    emu_tr_opt = {k: v[opt_idx] for k, v in emu_tr.items()}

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
    emu_wmodel.save(args.out_dir / "emu_ngmix_3d_quad.npz")

    # Evaluate emulator predictions on val and test populations at:
    # (a) uniform (phi=0), (b) emu_opt, and (c) direct_ngmix_3d_quad!
    phi_zero = np.zeros(9, dtype=np.float32)
    phi_emu = np.asarray(emu_opt_info["phi_opt"], dtype=np.float32)
    d3 = direct_models["direct_ngmix_3d_quad"]
    phi_dir = _pack_quad_phi(d3.params["alpha"], d3.params["B"]).astype(np.float32)

    emu_preds = {}
    for split_name, ds in (("val", emu_va), ("test", emu_te)):
        emu_preds[split_name] = {
            "uniform": predict_emulator_metrics(tmodel, ds, phi_zero, mean_3d, scale_3d),
            "emu_ngmix_3d_quad": predict_emulator_metrics(tmodel, ds, phi_emu, mean_3d, scale_3d),
            "direct_ngmix_3d_quad": predict_emulator_metrics(
                tmodel, ds, phi_dir, mean_3d, scale_3d
            ),
        }
    (args.out_dir / "emu_predictions.json").write_text(json.dumps(emu_preds, indent=2) + "\n")
    print(f"Rung 4 complete in {time.time() - t_emu:.1f}s", flush=True)

    # ---- Rung 5: Learned conditional radial score estimator ----
    score_specs = [
        ("score_snr_size", "snr_size", 0.0, 1e-4, 120, 0.02),
        ("score_ngmix_branch", "ngmix_branch", 0.0, 2e-4, 140, 0.02),
        ("score_all_obs_noneigh", "all_obs_noneigh", 0.0, 3e-4, 140, 0.02),
        ("score_all_obs", "all_obs", 0.0, 3e-4, 140, 0.02),
        ("score_ngmix_branch_mpen500", "ngmix_branch", 500.0, 2e-4, 140, 0.02),
    ]
    for name, fs, lm, wd, steps, lr in score_specs:
        out_p = args.out_dir / f"{name}.npz"
        t1 = time.time()
        print(f"\n=== Training {name} ({fs}, lambda_m={lm}) ===", flush=True)
        smdl = train_conditional_score(
            shard_paths,
            name=name,
            feature_set=fs,
            lambda_m=lm,
            weight_decay=wd,
            steps=steps,
            lr=lr,
            sub_batch_rows=400_000,
            preload=args.preload,
        )
        smdl.save(out_p)
        print(f"Saved {out_p.name} in {time.time() - t1:.1f}s", flush=True)

    print(f"\n[gpu-bundle] ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
