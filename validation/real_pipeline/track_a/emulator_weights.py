"""Rung 4: Emulator-in-the-loop weight optimization via ``narcissus.observe.transfer``.

Fits a real-ShapePipe ``TransferModel`` (``Detection``, 8-component 3D
``Measurement`` MDN over ``(log_snr, log_size, log_g_err)``, ``Shapes``,
``ShearResponse``, and ``ShearCoupling``) strictly on ``dark_rc2`` train blocks,
optimizes the exact same 9-parameter quadratic weight family as Rung 3 through
exact Genz-Cholesky quadrature expectations (``selection.selected_sample``), and
returns both the learned weight model (as a ``DirectWeightModel`` scored by the
referee on real arms) and the emulator's own predictions beside the measured
values.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ..cache import load_obs, load_truth
from ..schema import ARMS, CACHE_DIR, H_MCAL, Z_EDGES
from ..scorer import metacal_select, preselect_mask
from ..split import tiles_for_split
from .direct_weights import DirectWeightModel
from .features import build_branch_view, extract_features

EMU_INPUT_NAMES: tuple[str, ...] = (
    "mag_true",
    "z_true",
    "is_blend",
    "flux_frac",
    "seeing",
    "depth",
    "log_density",
    "log_t_psf",
    "e_psf_amp",
    "n_epoch",
)

EMU_OUTPUT_NAMES: tuple[str, ...] = ("log_snr", "log_size", "log_g_err")

_EMU_OBS_COLS: tuple[str, ...] = (
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "N_EPOCH",
    "MAG_AUTO",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_N_EPOCH",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_RECONV_NOSHEAR",
    "TILE_SEEING_FWHM",
    "TILE_DEPTH_MAG",
    "TILE_DET_DENSITY",
    "NGMIX_G1_NOSHEAR",
    "NGMIX_G2_NOSHEAR",
    "NGMIX_G1_1P",
    "NGMIX_G2_1P",
    "NGMIX_G1_1M",
    "NGMIX_G2_1M",
    "NGMIX_G1_2P",
    "NGMIX_G2_2P",
    "NGMIX_G1_2M",
    "NGMIX_G2_2M",
    "NGMIX_G1_ERR_NOSHEAR",
    "NGMIX_G2_ERR_NOSHEAR",
    "NGMIX_G1_ERR_1P",
    "NGMIX_G2_ERR_1P",
    "NGMIX_G1_ERR_1M",
    "NGMIX_G2_ERR_1M",
    "NGMIX_G1_ERR_2P",
    "NGMIX_G2_ERR_2P",
    "NGMIX_G1_ERR_2M",
    "NGMIX_G2_ERR_2M",
    "NGMIX_FLAGS_NOSHEAR",
    "NGMIX_FLAGS_1P",
    "NGMIX_FLAGS_1M",
    "NGMIX_FLAGS_2P",
    "NGMIX_FLAGS_2M",
    "NGMIX_T_NOSHEAR",
    "NGMIX_T_1P",
    "NGMIX_T_1M",
    "NGMIX_T_2P",
    "NGMIX_T_2M",
    "NGMIX_T_ERR_NOSHEAR",
    "NGMIX_T_ERR_1P",
    "NGMIX_T_ERR_1M",
    "NGMIX_T_ERR_2P",
    "NGMIX_T_ERR_2M",
    "NGMIX_FLUX_NOSHEAR",
    "NGMIX_FLUX_1P",
    "NGMIX_FLUX_1M",
    "NGMIX_FLUX_2P",
    "NGMIX_FLUX_2M",
    "NGMIX_FLUX_ERR_NOSHEAR",
    "NGMIX_FLUX_ERR_1P",
    "NGMIX_FLUX_ERR_1M",
    "NGMIX_FLUX_ERR_2P",
    "NGMIX_FLUX_ERR_2M",
)


def _noop_lensing(inputs, kappa, shear_u, e_abs):
    """Identity lensing transform: all shear-observable coupling is learned in ShearCoupling."""
    return dict(inputs)


def build_emulator_dataset(
    split: str,
    *,
    cache_dir: Path = CACHE_DIR,
    max_rows: int | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Extract truth+condition inputs and 5-branch 3D observables for ``split``.

    Keeps all preselected rows with finite truth (``N_TRUTH >= 1``) so the
    ``Detection`` layer learns ``P(ngmix_flags == 0 & finite)``, while the
    3D ``Measurement`` MDN models ``(log_snr, log_size, log_g_err)`` across the
    full preselected sample so the metacal cut box ``(10<snr<500, 0.4<size<9)``
    is integrated analytically by ``selected_sample``.
    """
    tiles = tiles_for_split(split)
    cols_out: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            *EMU_INPUT_NAMES,
            "detected",
            "sel_mcal",
            "log_snr",
            "log_size",
            "log_g_err",
            "e_obs",
            "e_psf",
            "e_plus",
            "e_minus",
            "y_plus_snr",
            "y_minus_snr",
            "y_plus_size",
            "y_minus_size",
            "y_plus_gerr",
            "y_minus_gerr",
        )
    }

    for tile in tiles:
        for ai, arm in enumerate(ARMS):
            obs = load_obs("dark_rc2", tile, arm, columns=_EMU_OBS_COLS, cache_dir=cache_dir)
            pre = preselect_mask(obs)
            # 4-arm balanced subsampling: every unique galaxy enters once with symmetric shear
            idx_mod = (np.arange(len(pre)) & 3) == ai
            keep = pre & idx_mod
            if not np.any(keep):
                continue

            tru = load_truth(
                "dark_rc2",
                tile,
                arm,
                columns=("MAG_TRUE", "Z_TRUE", "N_TRUTH", "FLUX_FRAC"),
                cache_dir=cache_dir,
            )
            has_truth = (
                (tru["N_TRUTH"] >= 1)
                & np.isfinite(tru["MAG_TRUE"])
                & np.isfinite(tru["Z_TRUE"])
            )
            keep = keep & has_truth
            if not np.any(keep):
                continue

            # Single-branch views for NOSHEAR, 1P, 1M, 2P, 2M
            v_ns = build_branch_view(obs, "NOSHEAR")
            v_1p = build_branch_view(obs, "1P")
            v_1m = build_branch_view(obs, "1M")
            v_2p = build_branch_view(obs, "2P")
            v_2m = build_branch_view(obs, "2M")

            # Clean ngmix measurement flag (passes ngmix fit with positive snr/size)
            snr_ns = v_ns["snr"][keep]
            size_ns = v_ns["size"][keep]
            g1e_ns = v_ns["g1_err"][keep].astype(np.float64)
            g2e_ns = v_ns["g2_err"][keep].astype(np.float64)
            gerr_ns = np.sqrt(0.5 * (g1e_ns * g1e_ns + g2e_ns * g2e_ns))
            det_ok = (
                (v_ns["ngmix_flags"][keep] == 0)
                & np.isfinite(snr_ns)
                & (snr_ns > 2.0)
                & (snr_ns < 2000.0)
                & np.isfinite(size_ns)
                & (size_ns > 0.08)
                & (size_ns < 30.0)
                & np.isfinite(gerr_ns)
                & (gerr_ns > 1e-4)
                & (gerr_ns < 2.0)
                & np.isfinite(v_ns["g1"][keep])
                & np.isfinite(v_ns["g2"][keep])
            )
            sel_mc = metacal_select(v_ns)[keep]

            # Truth & condition inputs
            mag_t = np.clip(tru["MAG_TRUE"][keep], 15.0, 30.0).astype(np.float32)
            z_t = np.clip(tru["Z_TRUE"][keep], 0.0, 4.0).astype(np.float32)
            is_bl = (tru["N_TRUTH"][keep] > 1).astype(np.float32)
            ff = np.clip(np.nan_to_num(tru["FLUX_FRAC"][keep], nan=1.0), 0.0, 1.0).astype(
                np.float32
            )
            seeing = np.clip(obs["TILE_SEEING_FWHM"][keep], 0.3, 1.5).astype(np.float32)
            depth = np.clip(obs["TILE_DEPTH_MAG"][keep], 21.0, 27.0).astype(np.float32)
            log_dens = np.log(np.clip(obs["TILE_DET_DENSITY"][keep], 1e3, 1e6)).astype(np.float32)
            log_tpsf = np.log(np.clip(obs["NGMIX_T_PSF_ORIG_NOSHEAR"][keep], 1e-2, 10.0)).astype(
                np.float32
            )
            gp1 = np.nan_to_num(obs["NGMIX_G1_PSF_ORIG_NOSHEAR"][keep], nan=0.0).astype(np.float32)
            gp2 = np.nan_to_num(obs["NGMIX_G2_PSF_ORIG_NOSHEAR"][keep], nan=0.0).astype(np.float32)
            epsf_amp = np.hypot(gp1, gp2).astype(np.float32)
            nepoch = np.clip(obs["N_EPOCH"][keep], 1.0, 20.0).astype(np.float32)

            # Measured 3D outputs on NOSHEAR and on sheared branches
            y_ns = extract_features(v_ns, "ngmix_3d", mask=keep)
            y_1p = extract_features(v_1p, "ngmix_3d", mask=keep)
            y_1m = extract_features(v_1m, "ngmix_3d", mask=keep)
            y_2p = extract_features(v_2p, "ngmix_3d", mask=keep)
            y_2m = extract_features(v_2m, "ngmix_3d", mask=keep)

            ok1 = (v_1p["ngmix_flags"][keep] == 0) & (v_1m["ngmix_flags"][keep] == 0)
            ok2 = (v_2p["ngmix_flags"][keep] == 0) & (v_2m["ngmix_flags"][keep] == 0)

            e_obs = np.column_stack(
                [
                    np.nan_to_num(v_ns["g1"][keep], nan=0.0),
                    np.nan_to_num(v_ns["g2"][keep], nan=0.0),
                ]
            ).astype(np.float32)
            e_psf = np.column_stack([gp1, gp2]).astype(np.float32)
            e_plus = np.column_stack(
                [
                    np.where(ok1, v_1p["g1"][keep], np.nan),
                    np.where(ok2, v_2p["g2"][keep], np.nan),
                ]
            ).astype(np.float32)
            e_minus = np.column_stack(
                [
                    np.where(ok1, v_1m["g1"][keep], np.nan),
                    np.where(ok2, v_2m["g2"][keep], np.nan),
                ]
            ).astype(np.float32)

            yp_snr = np.column_stack(
                [np.where(ok1, y_1p[:, 0], np.nan), np.where(ok2, y_2p[:, 0], np.nan)]
            ).astype(np.float32)
            ym_snr = np.column_stack(
                [np.where(ok1, y_1m[:, 0], np.nan), np.where(ok2, y_2m[:, 0], np.nan)]
            ).astype(np.float32)
            yp_siz = np.column_stack(
                [np.where(ok1, y_1p[:, 1], np.nan), np.where(ok2, y_2p[:, 1], np.nan)]
            ).astype(np.float32)
            ym_siz = np.column_stack(
                [np.where(ok1, y_1m[:, 1], np.nan), np.where(ok2, y_2m[:, 1], np.nan)]
            ).astype(np.float32)
            yp_ger = np.column_stack(
                [np.where(ok1, y_1p[:, 2], np.nan), np.where(ok2, y_2p[:, 2], np.nan)]
            ).astype(np.float32)
            ym_ger = np.column_stack(
                [np.where(ok1, y_1m[:, 2], np.nan), np.where(ok2, y_2m[:, 2], np.nan)]
            ).astype(np.float32)

            cols_out["mag_true"].append(mag_t)
            cols_out["z_true"].append(z_t)
            cols_out["is_blend"].append(is_bl)
            cols_out["flux_frac"].append(ff)
            cols_out["seeing"].append(seeing)
            cols_out["depth"].append(depth)
            cols_out["log_density"].append(log_dens)
            cols_out["log_t_psf"].append(log_tpsf)
            cols_out["e_psf_amp"].append(epsf_amp)
            cols_out["n_epoch"].append(nepoch)
            cols_out["detected"].append(det_ok.astype(np.uint8))
            cols_out["sel_mcal"].append(sel_mc.astype(np.uint8))
            cols_out["log_snr"].append(y_ns[:, 0])
            cols_out["log_size"].append(y_ns[:, 1])
            cols_out["log_g_err"].append(y_ns[:, 2])
            cols_out["e_obs"].append(e_obs)
            cols_out["e_psf"].append(e_psf)
            cols_out["e_plus"].append(e_plus)
            cols_out["e_minus"].append(e_minus)
            cols_out["y_plus_snr"].append(yp_snr)
            cols_out["y_minus_snr"].append(ym_snr)
            cols_out["y_plus_size"].append(yp_siz)
            cols_out["y_minus_size"].append(ym_siz)
            cols_out["y_plus_gerr"].append(yp_ger)
            cols_out["y_minus_gerr"].append(ym_ger)

    data = {k: np.concatenate(v, axis=0) for k, v in cols_out.items()}
    if max_rows is not None and len(data["detected"]) > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(data["detected"]), size=max_rows, replace=False))
        data = {k: v[idx] for k, v in data.items()}
    return data


def fit_transfer_emulator(
    train_ds: Mapping[str, np.ndarray],
    *,
    seed: int = 42,
    steps_det: int = 12_000,
    steps_meas: int = 20_000,
    steps_shapes: int = 12_000,
    steps_resp: int = 15_000,
    steps_coup: int = 15_000,
):
    """Fit all 5 ``narcissus.observe.transfer`` layers on ``dark_rc2`` train blocks."""
    from narcissus.observe import transfer

    key = jax.random.PRNGKey(seed)
    k_det, k_meas, k_sh, k_resp, k_coup = jax.random.split(key, 5)

    inputs_all = {k: jnp.asarray(train_ds[k], dtype=jnp.float32) for k in EMU_INPUT_NAMES}
    det_mask = np.asarray(train_ds["detected"], dtype=bool)
    inputs_det = {k: jnp.asarray(train_ds[k][det_mask], dtype=jnp.float32) for k in EMU_INPUT_NAMES}
    outputs_det = {
        k: jnp.asarray(train_ds[k][det_mask], dtype=jnp.float32) for k in EMU_OUTPUT_NAMES
    }

    print(
        f"[emu] Fitting Detection (N={len(det_mask):,}, det_frac={det_mask.mean():.4f})...",
        flush=True,
    )
    det_layer = transfer.fit_detection(
        inputs_all,
        jnp.asarray(det_mask, dtype=jnp.float32),
        key=k_det,
        hidden=(64, 64),
        steps=steps_det,
    )

    print(f"[emu] Fitting 3D Measurement MDN (N={int(det_mask.sum()):,})...", flush=True)
    meas_layer = transfer.fit_measurement(
        inputs_det,
        outputs_det,
        key=k_meas,
        n_components=8,
        hidden=(128, 128),
        steps=steps_meas,
    )

    print("[emu] Fitting Shapes layer...", flush=True)
    e_obs_det = jnp.asarray(train_ds["e_obs"][det_mask], dtype=jnp.float32)
    e_psf_det = jnp.asarray(train_ds["e_psf"][det_mask], dtype=jnp.float32)
    e_int_zero = jnp.zeros_like(e_obs_det)
    shapes_layer = transfer.fit_shapes(
        inputs_det,
        e_int_zero,
        e_psf_det,
        e_obs_det,
        key=k_sh,
        hidden=(64, 64),
        steps=steps_shapes,
    )

    print("[emu] Fitting ShearResponse layer...", flush=True)
    e_plus_det = jnp.asarray(train_ds["e_plus"][det_mask], dtype=jnp.float32)
    e_minus_det = jnp.asarray(train_ds["e_minus"][det_mask], dtype=jnp.float32)
    resp_layer = transfer.fit_shear_response(
        inputs_det,
        e_plus_det,
        e_minus_det,
        step=H_MCAL,
        key=k_resp,
        hidden=(32, 32),
        steps=steps_resp,
    )

    print("[emu] Fitting ShearCoupling layer (obs_params + resp_params)...", flush=True)
    y_plus = {
        "log_snr": train_ds["y_plus_snr"][det_mask],
        "log_size": train_ds["y_plus_size"][det_mask],
        "log_g_err": train_ds["y_plus_gerr"][det_mask],
    }
    y_minus = {
        "log_snr": train_ds["y_minus_snr"][det_mask],
        "log_size": train_ds["y_minus_size"][det_mask],
        "log_g_err": train_ds["y_minus_gerr"][det_mask],
    }
    y_obs = {k: train_ds[k][det_mask] for k in EMU_OUTPUT_NAMES}
    inputs_det_np = {k: np.asarray(train_ds[k][det_mask], dtype=np.float32) for k in EMU_INPUT_NAMES}
    coup_layer = transfer.fit_shear_coupling(
        meas_layer,
        shapes_layer,
        resp_layer,
        inputs_det_np,
        e_plus=train_ds["e_plus"][det_mask],
        e_minus=train_ds["e_minus"][det_mask],
        y_plus=y_plus,
        y_minus=y_minus,
        y_obs=y_obs,
        step=H_MCAL,
        key=k_coup,
        lensing_fn=_noop_lensing,
        hidden=(32, 32),
        steps=steps_coup,
    )

    return transfer.TransferModel(
        detection=det_layer,
        measurement=meas_layer,
        shapes=shapes_layer,
        response=resp_layer,
        coupling=coup_layer,
    )


def _pack_quad_phi(alpha: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    b_sym = 0.5 * (b_mat + b_mat.T)
    triu_i = np.triu_indices(len(alpha))
    return np.concatenate([alpha, b_sym[triu_i]])


def _unpack_quad_phi_jax(phi: jax.Array, d: int = 3) -> tuple[jax.Array, jax.Array]:
    alpha = phi[:d]
    b_vals = phi[d:]
    idx = np.triu_indices(d)
    b = jnp.zeros((d, d), dtype=phi.dtype)
    b = b.at[idx].set(b_vals)
    b = b + b.T - jnp.diag(jnp.diag(b))
    return alpha, b


def _make_emu_population(ds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pack a dataset dict into the float64 population mapping for ``selection.selected_sample``."""
    z = np.asarray(ds["z_true"], dtype=np.float64)
    edges = np.asarray(Z_EDGES, dtype=np.float64)
    # 5-column bin_prob: overall (col 0) + 4 true-z bins (cols 1..4)
    n = len(z)
    bin_prob = np.zeros((n, 5), dtype=np.float64)
    bin_prob[:, 0] = 1.0
    for bi in range(4):
        in_b = (z >= edges[bi]) & (z < edges[bi + 1])
        bin_prob[in_b, bi + 1] = 1.0
    pop: dict[str, np.ndarray] = {k: np.asarray(ds[k], dtype=np.float64) for k in EMU_INPUT_NAMES}
    pop["z"] = z
    pop["bin_prob"] = bin_prob
    pop["e_psf"] = np.asarray(ds["e_psf"], dtype=np.float64)
    return pop


def _emu_cond_base(
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    clip_c: float = 4.0,
    n_quad: int = 4,
    chunk_size: int = 8192,
) -> dict[str, Any]:
    mean_j = jnp.asarray(mean, dtype=jnp.float64)
    scale_j = jnp.asarray(scale, dtype=jnp.float64)

    def cuts_fn(phi, inp):
        return {
            "log_snr": (float(np.log(10.0)), float(np.log(500.0))),
            "log_size": (float(np.log(0.4)), float(np.log(9.0))),
            "log_g_err": (None, None),
        }

    def weight_fn(y: dict[str, jax.Array], phi: jax.Array, inp: Any) -> jax.Array:
        u0 = (y["log_snr"] - mean_j[0]) / scale_j[0]
        u1 = (y["log_size"] - mean_j[1]) / scale_j[1]
        u2 = (y["log_g_err"] - mean_j[2]) / scale_j[2]
        u = jnp.stack([u0, u1, u2], axis=-1)
        alpha, b_sym = _unpack_quad_phi_jax(phi, d=3)
        lin = jnp.einsum("...d,d->...", u, alpha)
        quad = 0.5 * jnp.einsum("...i,ij,...j->...", u, b_sym, u)
        return jnp.exp(clip_c * jnp.tanh((lin + quad) / clip_c))

    return {
        "outputs": EMU_OUTPUT_NAMES,
        "z_edges": np.array([0.1, 0.38, 0.55, 0.75, 1.2], dtype=np.float64),
        "cuts_fn": cuts_fn,
        "weight_fn": weight_fn,
        "lensing_fn": _noop_lensing,
        "n_quad": n_quad,
        "chunk_size": chunk_size,
    }


def _prepare_emu_cache(
    model: Any,
    ds: Mapping[str, np.ndarray],
    *,
    chunk_size: int = 8192,
) -> dict[str, Any]:
    """Precompute TransferModel layer outputs in float64 (identical to selection.prepare_sample_cache)."""
    from narcissus.observe import transfer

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
        w_m, mu_m, chol_m = transfer._sub_gaussian(model.measurement, c_inp, EMU_OUTPUT_NAMES)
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
        dxi = transfer._mlp(model.coupling.obs_params, xc).astype(jnp.float64)
        c_r = transfer._mlp(model.coupling.resp_params, xc).astype(jnp.float64)
        return p_det, w_m, mu_m, chol_m, r_obj, var_e_obj, dxi, c_r

    layers = jax.lax.map(lambda args: _layer_one(*args), (inp_c, epsf_sq_c))
    return {"layers": layers, "bin_prob": bin_c, "mask": mask_c, "n": float(n)}


def _eval_emu_from_cache(
    cache: dict[str, Any],
    phi: jax.Array,
    mean: jax.Array,
    scale: jax.Array,
    *,
    clip_c: float = 4.0,
    n_quad: int = 4,
) -> dict[str, jax.Array]:
    """Exact Genz-Cholesky expectation + ShearCoupling JVP matching selection.selected_sample."""
    from narcissus.observe import transfer

    bounds = {
        "log_snr": (float(np.log(10.0)), float(np.log(500.0))),
        "log_size": (float(np.log(0.4)), float(np.log(9.0))),
        "log_g_err": (None, None),
    }

    def _w_fn(y: dict[str, jax.Array]) -> jax.Array:
        u = jnp.stack(
            [
                (y["log_snr"] - mean[0]) / scale[0],
                (y["log_size"] - mean[1]) / scale[1],
                (y["log_g_err"] - mean[2]) / scale[2],
            ],
            axis=-1,
        )
        alpha, b_sym = _unpack_quad_phi_jax(phi, d=3)
        lin = jnp.einsum("...d,d->...", u, alpha)
        quad = 0.5 * jnp.einsum("...i,ij,...j->...", u, b_sym, u)
        return jnp.exp(clip_c * jnp.tanh((lin + quad) / clip_c))

    def _chunk_eval(args):
        (p_det, w_m, mu_m, chol_m, r_obj, var_e_obj, dxi, c_r), c_bin, c_mask = args
        y_bar = jnp.sum(w_m[..., None] * mu_m, axis=1)

        def _fused(y: dict[str, jax.Array]):
            wy = _w_fn(y)
            dr = (
                c_r[:, None, None, 0] * (y["log_snr"] - y_bar[:, None, None, 0])
                + c_r[:, None, None, 1] * (y["log_size"] - y_bar[:, None, None, 1])
                + c_r[:, None, None, 2] * (y["log_g_err"] - y_bar[:, None, None, 2])
            )
            dr = jnp.clip(dr, -0.5, 0.5)
            return wy, wy * wy, wy * (r_obj[:, None, None] + dr)

        w1, w2, wr = transfer._expectation_from_gaussian(
            w_m, mu_m, chol_m, _fused, EMU_OUTPUT_NAMES, bounds=bounds, n_quad=n_quad
        )
        e_w1 = p_det * w1
        e_w2 = p_det * w2
        e_wr = p_det * wr

        dxi_b = jnp.broadcast_to(dxi[:, None, :], mu_m.shape)
        _, dw_dshear = jax.jvp(
            lambda m: p_det
            * transfer._expectation_from_gaussian(
                w_m, m, chol_m, _w_fn, EMU_OUTPUT_NAMES, bounds=bounds, n_quad=n_quad
            ),
            (mu_m,),
            (dxi_b,),
        )

        wb = c_mask[:, None] * c_bin
        s1 = jnp.einsum("nb,n->b", wb, e_w1)
        s2 = jnp.einsum("nb,n->b", wb, e_w2)
        ve = jnp.einsum("nb,n->b", wb, e_w2 * var_e_obj)
        sr = jnp.einsum("nb,n->b", wb, e_wr)
        ssel = jnp.einsum("nb,n->b", wb, dw_dshear)
        return s1, s2, ve, sr, ssel

    outs = jax.lax.map(_chunk_eval, (cache["layers"], cache["bin_prob"], cache["mask"]))
    s1, s2, ve, sr, ssel = (jnp.sum(x, axis=0) for x in outs)
    eps = jnp.asarray(1e-30, dtype=jnp.float64)
    s1_s = jnp.maximum(s1, eps)
    s2_s = jnp.maximum(s2, eps)
    n_eff = (s1 * s1) / (cache["n"] * s2_s)
    sigma_e = jnp.sqrt(jnp.maximum(ve / s2_s, eps))
    r_gamma = sr / s1_s
    r_sel = ssel / s1_s
    r_total = r_gamma + r_sel
    return {
        "n_eff": n_eff,
        "sigma_e": sigma_e,
        "R_gamma": r_gamma,
        "R_sel": r_sel,
        "R_total": r_total,
    }


def predict_emulator_metrics(
    model: Any,
    ds: Mapping[str, np.ndarray],
    phi: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    clip_c: float = 4.0,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate emulator-predicted (n_eff, sigma_e, R_gamma, R_sel, R_total, shear_info)."""
    if cache is None:
        cache = _prepare_emu_cache(model, ds)
    out = _eval_emu_from_cache(
        cache,
        jnp.asarray(phi, dtype=jnp.float64),
        jnp.asarray(mean, dtype=jnp.float64),
        jnp.asarray(scale, dtype=jnp.float64),
        clip_c=clip_c,
    )
    ne = np.asarray(out["n_eff"], dtype=np.float64)
    se = np.asarray(out["sigma_e"], dtype=np.float64)
    rg = np.asarray(out["R_gamma"], dtype=np.float64)
    rs = np.asarray(out["R_sel"], dtype=np.float64)
    rt = np.asarray(out["R_total"], dtype=np.float64)
    sig_g = se / np.maximum(np.abs(rt), 1e-12)
    info = ne / (sig_g * sig_g)
    return {
        "overall": {
            "n_eff_frac": float(ne[0]),
            "sigma_e": float(se[0]),
            "R_shear": float(rg[0]),
            "R_sel": float(rs[0]),
            "R_total": float(rt[0]),
            "sigma_gamma": float(sig_g[0]),
            "shear_info_per_obj": float(info[0]),
        },
        "bins": {
            f"bin_{bi}": {
                "n_eff_frac": float(ne[bi]),
                "sigma_e": float(se[bi]),
                "R_shear": float(rg[bi]),
                "R_sel": float(rs[bi]),
                "R_total": float(rt[bi]),
                "sigma_gamma": float(sig_g[bi]),
                "shear_info_per_obj": float(info[bi]),
            }
            for bi in range(1, 5)
        },
    }


def optimize_weight_through_emulator(
    model: Any,
    train_pop_ds: Mapping[str, np.ndarray],
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    name: str = "emu_ngmix_3d_quad",
    clip_c: float = 4.0,
    weight_decay: float = 1e-4,
    maxiter: int = 80,
) -> tuple[DirectWeightModel, dict[str, Any]]:
    """Optimize the 9-parameter quadratic ``ngmix_3d`` weight through the TransferModel."""
    cache = _prepare_emu_cache(model, train_pop_ds)
    mean_j = jnp.asarray(mean, dtype=jnp.float64)
    scale_j = jnp.asarray(scale, dtype=jnp.float64)

    @jax.jit
    def loss_and_grad(phi: jax.Array, c):
        def _obj(p):
            out = _eval_emu_from_cache(c, p, mean_j, scale_j, clip_c=clip_c)
            ne0 = out["n_eff"][0]
            se0 = out["sigma_e"][0]
            rt0 = out["R_total"][0]
            info0 = ne0 * (rt0 * rt0) / jnp.maximum(se0 * se0, 1e-12)
            alpha, b_sym = _unpack_quad_phi_jax(p, d=3)
            reg = weight_decay * (jnp.sum(alpha * alpha) + jnp.sum(b_sym * b_sym))
            return -jnp.log(jnp.maximum(info0, 1e-12)) + reg

        return jax.value_and_grad(_obj)(phi)

    phi0 = np.zeros(9, dtype=np.float64)
    pred_uniform = predict_emulator_metrics(
        model, train_pop_ds, phi0, mean, scale, clip_c=clip_c, cache=cache
    )

    def _scipy_fn(x_np: np.ndarray):
        val, grad = loss_and_grad(jnp.asarray(x_np, dtype=jnp.float64), cache)
        return float(val), np.asarray(grad, dtype=np.float64)

    res = minimize(
        _scipy_fn,
        phi0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-3.0, 3.0)] * 9,
        options={"maxiter": maxiter, "ftol": 1e-10},
    )
    phi_opt = res.x.astype(np.float64)
    alpha_opt, b_opt = _unpack_quad_phi_jax(jnp.asarray(phi_opt), d=3)
    pred_opt = predict_emulator_metrics(
        model, train_pop_ds, phi_opt, mean, scale, clip_c=clip_c, cache=cache
    )
    info_ratio = pred_opt["overall"]["shear_info_per_obj"] / max(
        pred_uniform["overall"]["shear_info_per_obj"], 1e-30
    )
    print(
        f"[emu-opt] converged={res.success} nit={res.nit}: "
        f"I_emu/I_unif={info_ratio:.4f}, R_sh={pred_opt['overall']['R_shear']:.4f}, "
        f"R_sel={pred_opt['overall']['R_sel']:+.4f}",
        flush=True,
    )

    wmodel = DirectWeightModel(
        name=name,
        feature_set="ngmix_3d",
        family="quad",
        mean=mean.astype(np.float32),
        scale=scale.astype(np.float32),
        clip_c=clip_c,
        params={"alpha": np.asarray(alpha_opt, dtype=np.float32), "B": np.asarray(b_opt, dtype=np.float32)},
        metadata={
            "optimizer_success": bool(res.success),
            "optimizer_message": str(res.message),
            "nit": int(res.nit),
            "weight_decay": float(weight_decay),
            "emu_train_uniform": pred_uniform,
            "emu_train_opt": pred_opt,
            "emu_train_info_ratio_vs_uniform": float(info_ratio),
        },
    )
    return wmodel, {"phi_opt": phi_opt.tolist(), "uniform": pred_uniform, "opt": pred_opt}
