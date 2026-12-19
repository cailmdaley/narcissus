"""2D (log_snr, log_size) matched comparison between Rung 3 direct and Rung 4 emulator.

Uses the already-trained ``transfer_model.npz`` (exact 2D marginal of the 3D MDN
via ``transfer._sub_gaussian``) to test Rung 4 without ``log_g_err``'s strong
``|e|^2`` coupling, paired against the exact same 5-parameter 2D quadratic
weight trained directly on the real sheared arms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from narcissus.observe import transfer

from .direct_weights import DirectWeightModel
from .emulator_weights import (
    EMU_INPUT_NAMES,
    _make_emu_population,
    _pack_quad_phi,
    _unpack_quad_phi_jax,
)
from .train_gpu_bundle import load_padded_gpu_dataset, train_direct_gpu

OUT_2D = ("log_snr", "log_size")


def _prepare_2d_cache(model: Any, ds: dict[str, np.ndarray], chunk_size: int = 8192):
    pop = _make_emu_population(ds)
    n = len(pop["z"])
    n_chunks = (n + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - n

    def _chunk(a: np.ndarray) -> jax.Array:
        if pad:
            a = np.concatenate([a, np.repeat(a[-1:], pad, axis=0)], axis=0)
        return jnp.asarray(a.reshape(n_chunks, chunk_size, *a.shape[1:]), dtype=jnp.float64)

    mask = np.ones(n, dtype=np.float64)
    if pad:
        mask = np.concatenate([mask, np.zeros(pad, dtype=np.float64)])
    mask_c = jnp.asarray(mask.reshape(n_chunks, chunk_size), dtype=jnp.float64)
    bin_c = _chunk(pop["bin_prob"])
    epsf_sq_c = _chunk(np.sum(pop["e_psf"] ** 2, axis=-1))
    inp_c = {k: _chunk(pop[k]) for k in EMU_INPUT_NAMES}

    def _layer_one(c_inp, c_epsf_sq):
        p_det = transfer.detection_probability(model.detection, c_inp).astype(jnp.float64)
        w_m, mu_m, chol_m = transfer._sub_gaussian(model.measurement, c_inp, OUT_2D)
        w_m = w_m.astype(jnp.float64)
        mu_m = mu_m.astype(jnp.float64)
        chol_m = chol_m.astype(jnp.float64)
        xr = (
            transfer._stack(c_inp, model.response.input_names) - model.response.mean
        ) / model.response.scale
        r_obj = transfer._mlp(model.response.params, xr)[:, 0].astype(jnp.float64)
        xsh = (
            transfer._stack(c_inp, model.shapes.input_names) - model.shapes.mean
        ) / model.shapes.scale
        _, alpha_obj, log_sig = transfer._shape_coefficients(model.shapes.params, xsh)
        var_e_obj = 0.5 * (alpha_obj.astype(jnp.float64) ** 2) * c_epsf_sq + jnp.exp(
            2.0 * log_sig.astype(jnp.float64)
        )
        xc = (
            transfer._stack(c_inp, model.coupling.input_names) - model.coupling.mean
        ) / model.coupling.scale
        dxi = transfer._mlp(model.coupling.obs_params, xc)[:, :2].astype(jnp.float64)
        c_r = transfer._mlp(model.coupling.resp_params, xc)[:, :2].astype(jnp.float64)
        return p_det, w_m, mu_m, chol_m, r_obj, var_e_obj, dxi, c_r

    layers = jax.lax.map(lambda args: _layer_one(*args), (inp_c, epsf_sq_c))
    return {"layers": layers, "bin_prob": bin_c, "mask": mask_c, "n": float(n)}


def _eval_2d(cache, phi, mean, scale, clip_c: float = 4.0, n_quad: int = 6):
    bounds = {
        "log_snr": (float(np.log(10.0)), float(np.log(500.0))),
        "log_size": (float(np.log(0.4)), float(np.log(9.0))),
    }

    def _w_fn(y):
        u = jnp.stack(
            [(y["log_snr"] - mean[0]) / scale[0], (y["log_size"] - mean[1]) / scale[1]], axis=-1
        )
        alpha, b_sym = _unpack_quad_phi_jax(phi, d=2)
        lin = jnp.einsum("...d,d->...", u, alpha)
        quad = 0.5 * jnp.einsum("...i,ij,...j->...", u, b_sym, u)
        return jnp.exp(clip_c * jnp.tanh((lin + quad) / clip_c))

    def _chunk(args):
        (p_det, w_m, mu_m, chol_m, r_obj, var_e_obj, dxi, c_r), c_bin, c_mask = args
        y_bar = jnp.sum(w_m[..., None] * mu_m, axis=1)

        def _fused(y):
            wy = _w_fn(y)
            dr = c_r[:, None, None, 0] * (y["log_snr"] - y_bar[:, None, None, 0]) + c_r[
                :, None, None, 1
            ] * (y["log_size"] - y_bar[:, None, None, 1])
            dr = jnp.clip(dr, -0.5, 0.5)
            return wy, wy * wy, wy * (r_obj[:, None, None] + dr)

        w1, w2, wr = transfer._expectation_from_gaussian(
            w_m, mu_m, chol_m, _fused, OUT_2D, bounds=bounds, n_quad=n_quad
        )
        e_w1, e_w2, e_wr = p_det * w1, p_det * w2, p_det * wr
        dxi_b = jnp.broadcast_to(dxi[:, None, :], mu_m.shape)
        _, dw_dshear = jax.jvp(
            lambda m: p_det
            * transfer._expectation_from_gaussian(
                w_m, m, chol_m, _w_fn, OUT_2D, bounds=bounds, n_quad=n_quad
            ),
            (mu_m,),
            (dxi_b,),
        )
        wb = c_mask[:, None] * c_bin
        return (
            jnp.einsum("nb,n->b", wb, e_w1),
            jnp.einsum("nb,n->b", wb, e_w2),
            jnp.einsum("nb,n->b", wb, e_w2 * var_e_obj),
            jnp.einsum("nb,n->b", wb, e_wr),
            jnp.einsum("nb,n->b", wb, dw_dshear),
        )

    outs = jax.lax.map(_chunk, (cache["layers"], cache["bin_prob"], cache["mask"]))
    s1, s2, ve, sr, ssel = (jnp.sum(x, axis=0) for x in outs)
    eps = jnp.asarray(1e-30, dtype=jnp.float64)
    ne = (s1 * s1) / (cache["n"] * jnp.maximum(s2, eps))
    se = jnp.sqrt(jnp.maximum(ve / jnp.maximum(s2, eps), eps))
    rg = sr / jnp.maximum(s1, eps)
    rs = ssel / jnp.maximum(s1, eps)
    return {"n_eff": ne, "sigma_e": se, "R_gamma": rg, "R_sel": rs, "R_total": rg + rs}


def _summarize(out) -> dict[str, float]:
    ne = float(out["n_eff"][0])
    se = float(out["sigma_e"][0])
    rg = float(out["R_gamma"][0])
    rs = float(out["R_sel"][0])
    rt = float(out["R_total"][0])
    sg = se / max(abs(rt), 1e-12)
    return {
        "n_eff_frac": ne,
        "sigma_e": se,
        "R_shear": rg,
        "R_sel": rs,
        "R_total": rt,
        "sigma_gamma": sg,
        "shear_info_per_obj": ne / (sg * sg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    # 1. Train matched 5-param 2D direct quadratic on all 10 train shards (float32)
    shard_paths = sorted((args.data_dir / "train_blocks").glob("block_*.npz"))
    ds = load_padded_gpu_dataset(shard_paths, chunk_rows=1_000_000)
    d2 = train_direct_gpu(
        ds,
        name="direct_snr_size_quad",
        feature_set="snr_size",
        family="quad",
        lambda_m=0.0,
        weight_decay=1e-4,
        steps=120,
        lr=0.06,
    )
    d2.save(args.out_dir / "direct_snr_size_quad.npz")
    mean_2d, scale_2d = d2.mean.astype(np.float64), d2.scale.astype(np.float64)
    del ds

    # 2. Optimize exact same 5-param 2D quadratic through TransferModel in float64
    jax.config.update("jax_enable_x64", True)
    tmodel = transfer.load(args.out_dir / "transfer_model.npz")
    emu_tr = dict(np.load(args.data_dir / "emu_train.npz"))
    emu_va = dict(np.load(args.data_dir / "emu_val.npz"))
    emu_te = dict(np.load(args.data_dir / "emu_test.npz"))

    rng = np.random.default_rng(123)
    idx_tr = np.sort(rng.choice(len(emu_tr["detected"]), size=60_000, replace=False))
    tr_sub = {k: v[idx_tr] for k, v in emu_tr.items()}
    va_sub = {k: v[:80_000] for k, v in emu_va.items()}
    te_sub = {k: v[:80_000] for k, v in emu_te.items()}

    cache_tr = _prepare_2d_cache(tmodel, tr_sub)
    m_j = jnp.asarray(mean_2d, dtype=jnp.float64)
    s_j = jnp.asarray(scale_2d, dtype=jnp.float64)

    @jax.jit
    def loss_and_grad(phi, c):
        def _obj(p):
            out = _eval_2d(c, p, m_j, s_j)
            info0 = out["n_eff"][0] * (out["R_total"][0] ** 2) / jnp.maximum(out["sigma_e"][0] ** 2, 1e-12)
            a, b = _unpack_quad_phi_jax(p, d=2)
            return -jnp.log(jnp.maximum(info0, 1e-12)) + 1e-4 * (jnp.sum(a * a) + jnp.sum(b * b))

        return jax.value_and_grad(_obj)(phi)

    phi0 = np.zeros(5, dtype=np.float64)
    res = minimize(
        lambda x: tuple(
            y if i == 0 else np.asarray(y, dtype=np.float64)
            for i, y in enumerate(loss_and_grad(jnp.asarray(x, dtype=jnp.float64), cache_tr))
        ),
        phi0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-3.0, 3.0)] * 5,
        options={"maxiter": 80, "ftol": 1e-10},
    )
    phi_opt = res.x.astype(np.float64)
    a_opt, b_opt = _unpack_quad_phi_jax(jnp.asarray(phi_opt), d=2)
    e2 = DirectWeightModel(
        name="emu_snr_size_quad",
        feature_set="snr_size",
        family="quad",
        mean=mean_2d.astype(np.float32),
        scale=scale_2d.astype(np.float32),
        clip_c=4.0,
        params={"alpha": np.asarray(a_opt, dtype=np.float32), "B": np.asarray(b_opt, dtype=np.float32)},
        metadata={"converged": bool(res.success), "nit": int(res.nit), "phi_opt": phi_opt.tolist()},
    )
    e2.save(args.out_dir / "emu_snr_size_quad.npz")

    phi_dir = _pack_quad_phi(d2.params["alpha"], d2.params["B"]).astype(np.float64)
    preds_2d = {}
    for sname, sub in (("val", va_sub), ("test", te_sub)):
        c_s = _prepare_2d_cache(tmodel, sub)
        preds_2d[sname] = {
            "uniform": _summarize(_eval_2d(c_s, jnp.zeros(5, jnp.float64), m_j, s_j)),
            "emu_snr_size_quad": _summarize(_eval_2d(c_s, jnp.asarray(phi_opt), m_j, s_j)),
            "direct_snr_size_quad": _summarize(_eval_2d(c_s, jnp.asarray(phi_dir), m_j, s_j)),
        }
    (args.out_dir / "emu_predictions_2d.json").write_text(json.dumps(preds_2d, indent=2) + "\n")
    print(f"[2d-emu] converged={res.success} nit={res.nit} in {time.time()-t0:.1f}s", flush=True)
    print(json.dumps(preds_2d["val"], indent=2), flush=True)


if __name__ == "__main__":
    main()
