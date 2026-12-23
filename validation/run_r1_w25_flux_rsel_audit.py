#!/usr/bin/env python3
"""River 1 Wave 25 (Part 1): Audit Cail's `7194ac8` flux-through-the-cuts `observe.selection`
on UNIONS v2.2+ decoupled `genshear` (`gs_0.4_smooth`) vs `mcal_0.707` using the strictly
disjoint 10-tile train / 10-tile oracle real-sky Euclid DR1 Balrog split.

HARD BLINDING WALL: Strictly synthetic/injected Balrog + Euclid DR1 morphology + Fisher
forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1!
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from narcissus.observe import unions_flux_rsel_bright_stars as ufb

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
OUT_PATH = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w25_flux_rsel_part1.json")
CATALOG_PATH = DATA_DIR / "r1_w15_unions_balrog_catalog.npz"
W16_JSON = DATA_DIR / "r1_w16_calibrated_rsel_selection_opt.json"

Z_EDGES = np.linspace(0.0, 2.4, 49)
N_BINS = 4
ESTIMATORS = ("gs_0.4_smooth", "mcal_0.707")
PREFIX = {"gs_0.4_smooth": "gs", "mcal_0.707": "mc"}
G_STEP = {"gs_0.4_smooth": 0.02, "mcal_0.707": 0.01}


def log(*args: object) -> None:
    print(f"[r1w25-p1 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _extract_catalog(cat: np.lib.npyio.NpzFile, split: str, estimator: str) -> dict[str, np.ndarray]:
    ep = PREFIX[estimator]
    p = f"{split}_"
    d: dict[str, np.ndarray] = {
        "mag_r_true": np.asarray(cat[f"{p}mag_r_true"], dtype=np.float64),
        "hlr_true": np.asarray(cat[f"{p}hlr_true"], dtype=np.float64),
        "e_abs_true": np.asarray(cat[f"{p}e_abs_true"], dtype=np.float64),
        "e1_true": np.asarray(cat[f"{p}e1_true"], dtype=np.float64),
        "e2_true": np.asarray(cat[f"{p}e2_true"], dtype=np.float64),
        "psf_fwhm": np.asarray(cat[f"{p}psf_fwhm"], dtype=np.float64),
        "e1_psf": np.asarray(cat[f"{p}e1_psf"], dtype=np.float64),
        "e2_psf": np.asarray(cat[f"{p}e2_psf"], dtype=np.float64),
        "depth": np.asarray(cat[f"{p}depth"], dtype=np.float64),
        "z": np.asarray(cat[f"{p}z"], dtype=np.float64),
        "pop_weight": np.asarray(cat[f"{p}pop_weight"], dtype=np.float64),
        "bin_id": np.asarray(cat[f"{p}bin_id"], dtype=np.int64),
        "tile_id": np.asarray(cat[f"{p}tile_id"], dtype=np.int32),
        "r_gamma_ns": np.asarray(cat[f"{p}{ep}_r_gamma_ns"], dtype=np.float64),
    }
    arms = ("ns", "1p", "1m", "2p", "2m") if f"{p}{ep}_det_2p" in cat else ("ns", "1p", "1m")
    for arm in arms:
        d[f"det_{arm}"] = np.asarray(cat[f"{p}{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"{p}{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"{p}{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"{p}{ep}_t_ratio_{arm}"], dtype=np.float64)
        d[f"e1_{arm}"] = np.asarray(cat[f"{p}{ep}_e1_{arm}"], dtype=np.float64)
        d[f"e2_{arm}"] = np.asarray(cat[f"{p}{ep}_e2_{arm}"], dtype=np.float64)
    return d


def _build_population(cat: np.lib.npyio.NpzFile, split: str) -> dict[str, jax.Array]:
    p = f"{split}_"
    bin_id = np.asarray(cat[f"{p}bin_id"], dtype=np.int64)
    bin_prob = np.eye(N_BINS, dtype=np.float64)[bin_id]
    e_int = np.stack(
        [np.asarray(cat[f"{p}e1_true"], dtype=np.float64), np.asarray(cat[f"{p}e2_true"], dtype=np.float64)],
        axis=-1,
    )
    e_psf = np.stack(
        [np.asarray(cat[f"{p}e1_psf"], dtype=np.float64), np.asarray(cat[f"{p}e2_psf"], dtype=np.float64)],
        axis=-1,
    )
    return {
        "mag_r": jnp.asarray(cat[f"{p}mag_r_true"], dtype=jnp.float64),
        "hlr": jnp.asarray(cat[f"{p}hlr_true"], dtype=jnp.float64),
        "e_abs": jnp.asarray(cat[f"{p}e_abs_true"], dtype=jnp.float64),
        "psf_fwhm": jnp.asarray(cat[f"{p}psf_fwhm"], dtype=jnp.float64),
        "depth": jnp.asarray(cat[f"{p}depth"], dtype=jnp.float64),
        "e_int": jnp.asarray(e_int, dtype=jnp.float64),
        "e_psf": jnp.asarray(e_psf, dtype=jnp.float64),
        "z": jnp.asarray(cat[f"{p}z"], dtype=jnp.float64),
        "bin_prob": jnp.asarray(bin_prob, dtype=jnp.float64),
        "pop_weight": jnp.asarray(cat[f"{p}pop_weight"], dtype=jnp.float64),
    }


def main() -> None:
    t0 = time.time()
    cat = np.load(CATALOG_PATH, allow_pickle=True)
    w16 = json.loads(W16_JSON.read_text())
    density_scale = float(w16["parent_density_scale_arcmin2"])
    pop_oracle = _build_population(cat, "or")
    pop_train = _build_population(cat, "tr")
    spec = ufb.default_unions_fisher_spec()

    results: dict[str, object] = {
        "schema_version": "r1_w25_flux_rsel_part1_v1",
        "blinding_guardrail": "Strictly synthetic/injected Euclid DR1 Balrog + Fisher forecasts; ZERO real UNIONS galaxy shear, ZERO Q1.",
        "narcissus_base_commit": "e7d01d3",
        "flux_selection_commit": "7194ac8",
        "parent_density_scale_arcmin2": density_scale,
        "n_train": int(len(cat["tr_z"])),
        "n_oracle": int(len(cat["or_z"])),
        "estimators": {},
    }

    for idx_e, est in enumerate(ESTIMATORS):
        jax.clear_caches()
        te = time.time()
        log(f"=== Estimator: {est} ===")
        prior = ufb.unions_prior_for_estimator(est)
        g_step = G_STEP[est]
        tr_cat = _extract_catalog(cat, "tr", est)
        or_cat = _extract_catalog(cat, "or", est)
        w16_est = w16["estimators"][est]

        log("Fitting Cail 7194ac8 5-layer TransferModel (Detection, Measurement, Shapes(x,y), Response(x,y), ShearCoupling(x,y))...")
        model = ufb.fit_flux_transfer_model(
            tr_cat,
            g_step=g_step,
            key=jax.random.key(20261223 + 100 * idx_e),
            hidden=(32, 32),
            n_components=3,
            det_steps=2500,
            meas_steps=3500,
            shape_steps=3500,
            resp_steps=2500,
            coupling_steps=4500,
            batch_size=512,
        )

        # 1. Steepness ladder comparison against Wave 16's exact oracle & Wave 15/16 emulators
        log("Evaluating 11-point steepness ladder on disjoint 10-tile oracle population...")
        ladder_q6 = ufb.evaluate_flux_rsel_ladder(
            model,
            pop_oracle,
            prior.fiducial_cuts,
            z_edges=Z_EDGES,
            density_scale=density_scale,
            n_quad=6,
        )
        # Quadrature convergence check (n_quad = 4, 6, 8) on steep T_ratio (+1.5) and fiducial (0.0)
        ladder_q4 = ufb.evaluate_flux_rsel_ladder(
            model, pop_oracle, prior.fiducial_cuts, z_edges=Z_EDGES, density_scale=density_scale,
            slopes_t=(0.0, 1.5), slopes_snr=(), n_quad=4,
        )
        ladder_q8 = ufb.evaluate_flux_rsel_ladder(
            model, pop_oracle, prior.fiducial_cuts, z_edges=Z_EDGES, density_scale=density_scale,
            slopes_t=(0.0, 1.5), slopes_snr=(), n_quad=8,
        )
        quad_conv = {
            "fiducial_q4_vs_q8_max_abs": float(np.max(np.abs(np.array(ladder_q4[0]["flux_R_sel"]) - np.array(ladder_q8[0]["flux_R_sel"])))),
            "steep_T15_q4_vs_q8_max_abs": float(np.max(np.abs(np.array(ladder_q4[1]["flux_R_sel"]) - np.array(ladder_q8[1]["flux_R_sel"])))),
            "steep_T15_q6_vs_q8_max_abs": float(np.max(np.abs(np.array(ladder_q6[6]["flux_R_sel"]) - np.array(ladder_q8[1]["flux_R_sel"])))),
        }

        w16_rows = w16_est["oracle_ladder"]
        merged_ladder = []
        diffs_flux = []
        diffs_def = []
        diffs_cal = []
        for r_w16, r_flux in zip(w16_rows, ladder_q6):
            assert r_w16["axis"] == r_flux["axis"] and abs(r_w16["slope"] - r_flux["slope"]) < 1e-9
            or_r = np.asarray(r_w16["oracle_R_sel"], dtype=np.float64)
            def_r = np.asarray(r_w16["default_R_sel"], dtype=np.float64)
            cal_r = np.asarray(r_w16["calibrated_R_sel"], dtype=np.float64)
            flx_r = np.asarray(r_flux["flux_R_sel"], dtype=np.float64)
            diffs_flux.append(flx_r - or_r)
            diffs_def.append(def_r - or_r)
            diffs_cal.append(cal_r - or_r)
            merged_ladder.append(
                {
                    "axis": r_w16["axis"],
                    "slope": float(r_w16["slope"]),
                    "oracle_R_sel": r_w16["oracle_R_sel"],
                    "oracle_R_sel_err": r_w16["oracle_R_sel_err"],
                    "default_R_sel": r_w16["default_R_sel"],
                    "calibrated_w16_R_sel": r_w16["calibrated_R_sel"],
                    "flux_7194ac8_R_sel": r_flux["flux_R_sel"],
                }
            )

        rms_flux = float(np.sqrt(np.mean(np.square(np.concatenate(diffs_flux)))))
        rms_def = float(np.sqrt(np.mean(np.square(np.concatenate(diffs_def)))))
        rms_cal = float(np.sqrt(np.mean(np.square(np.concatenate(diffs_cal)))))
        # Steep T_ratio (+1.5, index 6) relative error vs oracle
        or_steep = np.asarray(merged_ladder[6]["oracle_R_sel"])
        flx_steep = np.asarray(merged_ladder[6]["flux_7194ac8_R_sel"])
        def_steep = np.asarray(merged_ladder[6]["default_R_sel"])
        cal_steep = np.asarray(merged_ladder[6]["calibrated_w16_R_sel"])
        steep_rel_flux = float(np.mean(np.abs(flx_steep - or_steep)) / max(np.mean(np.abs(or_steep)), 1e-6))
        steep_rel_def = float(np.mean(np.abs(def_steep - or_steep)) / max(np.mean(np.abs(or_steep)), 1e-6))
        steep_rel_cal = float(np.mean(np.abs(cal_steep - or_steep)) / max(np.mean(np.abs(or_steep)), 1e-6))

        log(
            f"{est} R_sel ladder RMS: old_default={rms_def:.5f}, w16_emp={rms_cal:.5f}, "
            f"new_7194ac8_flux={rms_flux:.5f} (reduction vs default: {rms_def / max(rms_flux, 1e-9):.2f}x)"
        )

        # 2. Exact gradient check on training population (n_quad=4, chunk_size=1024; 4/6/8 agree to ~1e-4)
        log("Checking jax.grad vs central FD parity on 9-param smooth weights...")
        grad_check = ufb.check_flux_weight_gradients(
            model,
            pop_train,
            prior,
            z_edges=Z_EDGES,
            density_scale=density_scale,
            fisher_spec=spec,
            n_quad=4,
            chunk_size=1024,
        )
        log(f"{est} grad check rel_l2_err = {grad_check['rel_l2_err']:.2e}")

        # 3. Gradient-optimised 9-param smooth weights trained strictly on 10-tile training population
        log("Running L-BFGS-B smooth-weight optimisation under 7194ac8 flux R_sel (training tiles only)...")
        opt = ufb.optimise_flux_smooth_weights(
            model,
            pop_train,
            prior,
            z_edges=Z_EDGES,
            density_scale=density_scale,
            fisher_spec=spec,
            cuts=prior.fiducial_cuts,
            n_quad=4,
            chunk_size=1024,
            maxiter=45,
        )

        # 4. Evaluate BOTH emulator (on disjoint oracle population) and disjoint 10-tile Balrog oracle!
        log("Evaluating disjoint 10-tile Balrog oracle closure for fiducial & 7194ac8-optimised smooth weights...")
        or_fid = ufb.evaluate_balrog_oracle_sample(
            or_cat,
            cuts=prior.fiducial_cuts,
            phi_weight=None,
            g_step=g_step,
            prior=prior,
            z_edges=Z_EDGES,
            density_scale=density_scale,
            fisher_spec=spec,
        )
        or_opt = ufb.evaluate_balrog_oracle_sample(
            or_cat,
            cuts=prior.fiducial_cuts,
            phi_weight=opt["phi_opt"],
            g_step=g_step,
            prior=prior,
            z_edges=Z_EDGES,
            density_scale=density_scale,
            fisher_spec=spec,
        )

        # Evaluate 7194ac8 emulator on the SAME disjoint oracle population for exact apples-to-apples closure
        cuts_arr = jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64)
        cond_or = {
            "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
            "outputs": ("mag_r", "log_s2n", "log_T_ratio"),
            "density_scale": density_scale,
            "n_quad": 6,
            "cuts_fn": lambda _phi, inp: ufb.unions_cuts_bounds(cuts_arr, inp),
            "weight_fn": ufb.quadratic_log_weight,
            "summary_fn": ufb.unions_summary_moments(prior),
        }
        cond_or["cache"] = ufb.selection.prepare_sample_cache(model, pop_oracle, cond_or)

        def _emu_eval(phi_vec):
            out = ufb.selection.selected_sample(jnp.asarray(phi_vec, dtype=jnp.float64), model, pop_oracle, cond_or)
            sdz, sm = ufb.unions_calibration_sigmas(out["moments"], prior)
            fm = ufb.unions_fisher_metrics(
                out["z_mid"], out["nz"], out["n_eff"], out["sigma_e"], out["R_total"], sdz, sm, spec=spec
            )
            return {
                "sigma_s8": float(fm["sigma_s8"]),
                "sigma_om": float(fm["sigma_om"]),
                "fom_s8_om": float(fm["fom_s8_om"]),
                "n_eff": [float(v) for v in np.asarray(out["n_eff"])],
                "sigma_e": [float(v) for v in np.asarray(out["sigma_e"])],
                "R_gamma": [float(v) for v in np.asarray(out["R_gamma"])],
                "R_sel": [float(v) for v in np.asarray(out["R_sel"])],
                "R_total": [float(v) for v in np.asarray(out["R_total"])],
            }

        emu_or_fid = _emu_eval(np.zeros(9))
        emu_or_opt = _emu_eval(opt["phi_opt"])

        rel_s8_closure_fid = (emu_or_fid["sigma_s8"] - or_fid["sigma_s8"]) / or_fid["sigma_s8"]
        rel_s8_closure_opt = (emu_or_opt["sigma_s8"] - or_opt["sigma_s8"]) / or_opt["sigma_s8"]
        oracle_s8_gain = (or_opt["sigma_s8"] - or_fid["sigma_s8"]) / or_fid["sigma_s8"]
        oracle_fom_gain = (or_opt["fom_s8_om"] - or_fid["fom_s8_om"]) / or_fid["fom_s8_om"]
        emu_s8_gain = (emu_or_opt["sigma_s8"] - emu_or_fid["sigma_s8"]) / emu_or_fid["sigma_s8"]
        emu_fom_gain = (emu_or_opt["fom_s8_om"] - emu_or_fid["fom_s8_om"]) / emu_or_fid["fom_s8_om"]

        log(
            f"{est} oracle closure: fid Δσ(S8)/σ={rel_s8_closure_fid:+.3%}, "
            f"opt Δσ(S8)/σ={rel_s8_closure_opt:+.3%} | oracle gain Δσ(S8)={oracle_s8_gain:+.2%}, "
            f"ΔFoM={oracle_fom_gain:+.2%} | S4 w_p99/p50={or_opt['weight_p99_over_p50'][-1]:.2f}"
        )

        results["estimators"][est] = {
            "ladder_summary": {
                "rms_default_w15": rms_def,
                "rms_calibrated_w16": rms_cal,
                "rms_flux_7194ac8": rms_flux,
                "reduction_vs_default": rms_def / max(rms_flux, 1e-12),
                "ratio_vs_w16_emp": rms_flux / max(rms_cal, 1e-12),
                "steep_T15_rel_err_default": steep_rel_def,
                "steep_T15_rel_err_w16_emp": steep_rel_cal,
                "steep_T15_rel_err_flux_7194ac8": steep_rel_flux,
            },
            "quadrature_convergence": quad_conv,
            "oracle_ladder": merged_ladder,
            "grad_check": grad_check,
            "optimisation": opt,
            "disjoint_oracle_closure": {
                "emulator_fid": emu_or_fid,
                "oracle_fid": or_fid,
                "emulator_opt": emu_or_opt,
                "oracle_opt": or_opt,
                "rel_sigma_s8_closure_fid": float(rel_s8_closure_fid),
                "rel_sigma_s8_closure_opt": float(rel_s8_closure_opt),
                "oracle_sigma_s8_gain": float(oracle_s8_gain),
                "oracle_fom_gain": float(oracle_fom_gain),
                "emulator_sigma_s8_gain": float(emu_s8_gain),
                "emulator_fom_gain": float(emu_fom_gain),
                "max_weight_p99_over_p50": float(max(or_opt["weight_p99_over_p50"])),
                "faint_bin_s4_weight_p99_over_p50": float(or_opt["weight_p99_over_p50"][-1]),
            },
            "runtime_sec": float(time.time() - te),
        }

    results["total_runtime_sec"] = float(time.time() - t0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    log(f"Wrote {OUT_PATH} in {results['total_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
