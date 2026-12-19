"""Production Pillar 4 GPU runner: 6-band UNIONS 5-stage ShapePipe oracle dataset & science A/B suite.

Generates paired `(+gamma, -gamma, 0)` (all 5 arms `noshear, 1p, 1m, 2p, 2m` with `rot90`
twins) Parquet datasets under ``/scratch/cdaley/narcissus-multiband/oracle_data/`` matching
the locked Pillar 4 <-> Pillar 5 schema (including all 6 systematic + mitigation knobs),
and executes controlled CRN A/B science experiments for:

- Q1 + Pair 3: Option A (`counter_psf_strength` sweep around Exp3C `0.60`) vs baseline
  SExtractor detection x metacalibration `m(z)`, `R_gamma`, `R_sel`, `Delta m_det`, and
  close-pair `T/T_PSF > 3` PSF leakage `alpha`.
- Q2 + Pairs 1, 2, 4, 5, 6: Joint `(m(z), Delta n(z))` shear-through-flux tomographic
  response (`Tractor -> frostz` vs `GAaP -> frostz`), faint `r = 24.5-27.5` background
  controlled A/B test of the `-117.5e-3` faint-compact real-sky Balrog bias, real-sky
  UNIONS tile `187.257` 6-band matched vs mismatched PSF Balrog, and controlled toggles
  of all 6 systematic + mitigation pairs.

Usage (on Rorqual H100 inside Slurm allocation):
    python -u validation/validate_multiband_oracle.py --mode pilot
    python -u validation/validate_multiband_oracle.py --mode full
    python -u validation/validate_multiband_oracle.py --mode real_balrog
    python -u validation/validate_multiband_oracle.py --mode science_ab
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from narcissus.images.multiband import (
    MultibandTileConditions,
    MultibandTileImage,
    compute_chromatic_psf_shifts,
    default_unions_band_conditions,
    inject_real_sky_balrog_6band,
    load_real_unions_6band_patch,
    render_multiband_tile,
)
from narcissus.images.sampling import (
    UNIONS_BANDS,
    UNIONS_TOMO_BIN_EDGES,
    UNIONS_ZEROPOINTS,
    make_multiband_paired_arms,
    sample_multiband_tile,
)
from narcissus.observe.shapepipe_oracle import (
    PairedTileJob,
    SelfContainedConfig,
    match_oracle_to_truth,
    run_five_stage_oracle,
    run_paired_arms_oracle,
    stream_paired_arms_oracle,
)

DEFAULT_ORACLE_DIR = Path("/scratch/cdaley/narcissus-multiband/oracle_data")
DEFAULT_SCIENCE_DIR = Path("/scratch/cdaley/narcissus-multiband/science_results")
DEFAULT_REAL_TILE_DIR = Path("/scratch/cdaley/narcissus-multiband/real_tiles/187.257")
SHEAR_STEP = 0.02


@dataclass(frozen=True)
class TileSpec:
    """Complete deterministic specification for one synthetic oracle tile."""

    tile_id: str
    split: str                  # "train" or "held_out"
    seed: int
    seeing_r: float
    psf_g1_r: float
    psf_g2_r: float
    depth_shift_mag: float
    zenith_deg: float
    parallactic_rad: float
    cluster_pair_fraction: float
    faint_bg_density: float
    cirrus_rms: float
    stray_light_amp: float
    psf_fit_noise_var: float
    # 6 systematic + mitigation knobs
    mit_chromatic_psf: float
    mit_star_split: float
    counter_psf_strength: float
    mit_matched_snr: float
    mit_fixnoise: float
    mit_homog_psf: float
    mit_matched_psf: float
    mit_tractor_sky: float
    detection_mode: str = "option_a"


def build_synthetic_tile_specs(n_tiles: int = 40) -> list[TileSpec]:
    """Build deterministic 40-tile design (first 8 = pilot: 6 train + 2 held_out; total 32 train + 8 held_out)."""
    specs: list[TileSpec] = []

    # Pilot 8 tiles (000..005 train, 006..007 held_out): deliberate coverage of all 6 mitigation pairs!
    pilot_presets = [
        # (seed, split, see, g1, g2, dmag, zen, pair_f, fbg, cir, stray, pvar, m_chr, m_spl, c_psf, m_snr, m_fix, m_hom, m_sky)
        (1000, "train",    0.68, +0.018, -0.012,  0.00, 28.0, 0.22,  90.0, 0.02, 0.00, 1.5e-5, 1.0, 1.0, 0.60, 1.0, 1.0, 0.0, 0.0),
        (1001, "train",    0.56, -0.025, +0.018, +0.30, 38.0, 0.12,  60.0, 0.00, 0.12, 4.0e-5, 0.0, 0.0, 0.00, 0.0, 0.5, 0.0, 1.0),
        (1002, "train",    0.88, +0.032, -0.022, -0.30, 44.0, 0.28, 130.0, 0.12, 0.20, 5.0e-5, 1.0, 1.0, 0.60, 1.0, 1.0, 1.0, 1.0),
        (1003, "train",    0.74, -0.015, -0.028, +0.15, 22.0, 0.18,   0.0, 0.05, 0.08, 0.0e-5, 0.5, 0.5, 0.30, 1.0, 0.0, 0.5, 0.5),
        (1004, "train",    0.62, +0.028, +0.020, -0.15, 34.0, 0.25, 110.0, 0.08, 0.15, 3.0e-5, 1.0, 0.0, 0.90, 0.0, 0.5, 1.0, 0.0),
        (1005, "train",    0.82, -0.030, +0.015, +0.05, 40.0, 0.08,  80.0, 0.00, 0.00, 2.5e-5, 0.0, 1.0, 0.60, 1.0, 1.0, 0.0, 1.0),
        (1006, "held_out", 0.66, +0.022, -0.016, +0.10, 32.0, 0.20, 100.0, 0.04, 0.10, 2.0e-5, 1.0, 1.0, 0.60, 1.0, 1.0, 0.0, 1.0),
        (1007, "held_out", 0.85, -0.026, -0.020, -0.25, 42.0, 0.26, 120.0, 0.10, 0.18, 4.5e-5, 0.0, 0.0, 0.00, 0.0, 0.0, 0.0, 0.0),
    ]
    for idx, row in enumerate(pilot_presets):
        (
            seed, split, see, g1, g2, dmag, zen, pair_f, fbg, cir, stray, pvar,
            m_chr, m_spl, c_psf, m_snr, m_fix, m_hom, m_sky,
        ) = row
        specs.append(
            TileSpec(
                tile_id=f"syn_{idx:03d}",
                split=split,
                seed=seed,
                seeing_r=see,
                psf_g1_r=g1,
                psf_g2_r=g2,
                depth_shift_mag=dmag,
                zenith_deg=zen,
                parallactic_rad=0.45 + 0.35 * idx,
                cluster_pair_fraction=pair_f,
                faint_bg_density=fbg,
                cirrus_rms=cir,
                stray_light_amp=stray,
                psf_fit_noise_var=pvar,
                mit_chromatic_psf=m_chr,
                mit_star_split=m_spl,
                counter_psf_strength=c_psf,
                mit_matched_snr=m_snr,
                mit_fixnoise=m_fix,
                mit_homog_psf=m_hom,
                mit_matched_psf=1.0,
                mit_tractor_sky=m_sky,
            )
        )

    # Tiles 008..039 (26 train + 6 held_out -> total 32 train + 8 held_out)
    rng = np.random.default_rng(20261219)
    # Discrete mitigation ladders so emulator sees sharp transitions + interior points
    c_psf_grid = [0.0, 0.30, 0.60, 0.60, 0.90, 1.0]
    m_fix_grid = [0.0, 0.5, 1.0, 1.0]
    m_bin_grid = [0.0, 0.5, 1.0, 1.0]

    for idx in range(len(pilot_presets), n_tiles):
        is_held = (idx >= n_tiles - 6)
        split = "held_out" if is_held else "train"
        see = float(rng.uniform(0.55, 0.95))
        g1 = float(rng.uniform(-0.038, 0.038))
        g2 = float(rng.uniform(-0.038, 0.038))
        dmag = float(rng.uniform(-0.40, 0.40))
        zen = float(rng.uniform(15.0, 48.0))
        par = float(rng.uniform(0.0, math.pi))
        pair_f = float(rng.uniform(0.05, 0.30))
        fbg = float(rng.choice([0.0, 50.0, 90.0, 110.0, 140.0]))
        cir = float(rng.choice([0.0, 0.0, 0.04, 0.09, 0.15]))
        stray = float(rng.choice([0.0, 0.0, 0.08, 0.16, 0.24]))
        pvar = float(rng.choice([0.0, 1.5e-5, 3.0e-5, 5.5e-5]))
        specs.append(
            TileSpec(
                tile_id=f"syn_{idx:03d}",
                split=split,
                seed=1000 + idx,
                seeing_r=see,
                psf_g1_r=g1,
                psf_g2_r=g2,
                depth_shift_mag=dmag,
                zenith_deg=zen,
                parallactic_rad=par,
                cluster_pair_fraction=pair_f,
                faint_bg_density=fbg,
                cirrus_rms=cir,
                stray_light_amp=stray,
                psf_fit_noise_var=pvar,
                mit_chromatic_psf=float(rng.choice(m_bin_grid)),
                mit_star_split=float(rng.choice(m_bin_grid)),
                counter_psf_strength=float(rng.choice(c_psf_grid)),
                mit_matched_snr=float(rng.choice([0.0, 1.0])),
                mit_fixnoise=float(rng.choice(m_fix_grid)),
                mit_homog_psf=float(rng.choice([0.0, 0.5, 1.0])),
                mit_matched_psf=1.0,
                mit_tractor_sky=float(rng.choice([0.0, 0.5, 1.0])),
            )
        )
    return specs[:n_tiles]


def _pack_paired_tile_table(
    *,
    tile_id: str,
    split: str,
    bg_mode: str,
    arms_matched: dict[str, dict[str, np.ndarray]],
    tile_img_ns: MultibandTileImage,
    cond_meta: dict[str, Any],
    cfg: SelfContainedConfig,
    mit_matched_psf: float = 1.0,
    psf_mismatch_dT_over_T: float = 0.0,
    zenith_deg: float = 28.0,
    parallactic_rad: float = 0.45,
) -> pa.Table:
    """Pack paired `(noshear, 1p, 1m, 2p, 2m)` + `rot90` twin rows into Pillar 5's exact Parquet schema."""
    blocks: list[dict[str, np.ndarray]] = []
    suffixes = ["", "_rot90"] if "noshear_rot90" in arms_matched else [""]

    for rot_idx, suf in enumerate(suffixes):
        ns = arms_matched[f"noshear{suf}"]
        n = len(ns["truth_object_id"])
        # Compute exact per-galaxy chromatic PSF shifts for Pair 1 conditioning
        c_dlnT, c_dg1, c_dg2 = compute_chromatic_psf_shifts(
            ns["b_ln_true"],
            ns["v_dcr_true"],
            T_psf_arcsec2=tile_img_ns.psf_T_arcsec2["r"],
            zenith_deg=zenith_deg,
            parallactic_rad=parallactic_rad,
        )
        # Total PSF dT/T combines chromatic shift + any real-sky Balrog analytical PSF mismatch
        psf_dT_tot = (c_dlnT + float(psf_mismatch_dT_over_T)).astype(np.float32)

        truth_id_out = ns["truth_object_id"].astype(np.int64) + np.int64(rot_idx * 10**11)
        row: dict[str, Any] = {
            # (1) IDs / weights
            "tile_id": np.full(n, tile_id, dtype=object),
            "split": np.full(n, split, dtype=object),
            "bg_mode": np.full(n, bg_mode, dtype=object),
            "rot90": np.full(n, rot_idx, dtype=np.int8),
            "truth_id": truth_id_out,
            "object_id": ns["det_object_id"].astype(np.int64),
            "tier": np.zeros(n, dtype=np.int8),
            "pop_weight": np.ones(n, dtype=np.float32),
            "ra": ns["ra"].astype(np.float64),
            "dec": ns["dec"].astype(np.float64),
            "x0": ns["x_px"].astype(np.float32),
            "y0": ns["y_px"].astype(np.float32),
            # (2) Truth
            "ebv": ns["ebv"].astype(np.float32),
            "z_true": ns["z_true"].astype(np.float32),
            "b_ln_true": ns["b_ln_true"].astype(np.float32),
            "v_dcr_true": ns["v_dcr_true"].astype(np.float32),
            "hlr": ns["hlr_true"].astype(np.float32),
            "sersic_n": ns["sersic_n_true"].astype(np.float32),
            "e_int_1": ns["e1_int"].astype(np.float32),
            "e_int_2": ns["e2_int"].astype(np.float32),
            "obj_type": ns["object_type"].astype(np.int8),
            # (3) Local survey conditions & systematic amplitudes
            "psf_T": np.full(n, float(tile_img_ns.psf_T_arcsec2["r"]), dtype=np.float32),
            "psf_e1": np.full(n, float(tile_img_ns.psf_g["r"][0]), dtype=np.float32),
            "psf_e2": np.full(n, float(tile_img_ns.psf_g["r"][1]), dtype=np.float32),
            "psf_dT_over_T": psf_dT_tot,
            "psf_de1_chrom": c_dg1.astype(np.float32),
            "psf_de2_chrom": c_dg2.astype(np.float32),
            "psf_fit_noise_var": np.full(n, float(cond_meta["psf_fit_noise_var"]), dtype=np.float32),
            "cirrus": np.full(n, float(cond_meta["cirrus_rms"]), dtype=np.float32),
            "stray_light_amp": np.full(n, float(cond_meta["stray_light_amp"]), dtype=np.float32),
            # (4) 6-pair mitigation knobs (float32 in [0, 1])
            "mit_chromatic_psf": np.full(n, float(cfg.mit_chromatic_psf), dtype=np.float32),
            "mit_star_split": np.full(n, float(cfg.mit_star_split), dtype=np.float32),
            "counter_psf_strength": np.full(n, float(cfg.counter_psf_strength), dtype=np.float32),
            "mit_matched_snr": np.full(n, float(cfg.mit_matched_snr), dtype=np.float32),
            "mit_fixnoise": np.full(n, float(cfg.mit_fixnoise), dtype=np.float32),
            "mit_homog_psf": np.full(n, float(cfg.mit_homog_psf), dtype=np.float32),
            "mit_matched_psf": np.full(n, float(mit_matched_psf), dtype=np.float32),
            "mit_tractor_sky": np.full(n, float(cfg.mit_tractor_sky), dtype=np.float32),
            # (5) Local blending / crowding
            "r_near": ns["r_near_arcsec"].astype(np.float32),
            "f_near": ns["f_near_ratio"].astype(np.float32),
            "blend_flux": ns["blend_flux"].astype(np.float32),
            "blend_dmag": ns["blend_dmag"].astype(np.float32),
            "n_blend_true": ns["n_blend_1p5"].astype(np.int16),
            "faint_bg_sb": ns["faint_bg_sb_r"].astype(np.float32),
            "dcolor_near_gr": ns["dcolor_near_gr"].astype(np.float32),
            # (6) Stage 2 detection
            "detected": ns["detected"].astype(bool),
            "psf_det": ns["psf_det"].astype(np.int8),
            "n_blend": ns["n_blend"].astype(np.int16),
            "mask_native": ns["mask_native"].astype(np.int16),
            "star_flag": ns["star_flag"].astype(bool),
            "snr_det": ns["snr_det"].astype(np.float32),
            # (7) Stage 3 Tractor scalars
            "rchisq_r": ns["rchisq_r"].astype(np.float32),
            "fracflux_r": ns["fracflux_r"].astype(np.float32),
            "fracmasked_r": ns["fracmasked_r"].astype(np.float32),
            "skysig_r": ns["skysig_r"].astype(np.float32),
            "skysig_i": ns["skysig_i"].astype(np.float32),
            "tractor_re": ns["tractor_re"].astype(np.float32),
            "tractor_n": ns["tractor_n"].astype(np.float32),
            "tractor_dchi2_psf": ns["tractor_dchi2_psf"].astype(np.float32),
            "tractor_flags": ns["tractor_flags"].astype(np.int16),
            # (8) Stage 4 frostz
            "z_phot": ns["z_phot"].astype(np.float32),
            "z_mc": ns["z_mc"].astype(np.float32),
            "z_sigma": ns["z_sigma"].astype(np.float32),
            "odds": ns["odds"].astype(np.float32),
            "chi2_min": ns["chi2_min"].astype(np.float32),
            "nband": ns["nband"].astype(np.int8),
            "b_ln": ns["b_ln_hat"].astype(np.float32),
            "v_dcr": ns["v_dcr_hat"].astype(np.float32),
            "chrom_valid": ns["chrom_valid"].astype(bool),
            "tomo_bin": ns["tomo_bin_hat"].astype(np.int16),
            "z_phot_gaap": ns["z_phot_gaap"].astype(np.float32),
            "tomo_bin_gaap": ns["tomo_bin_gaap"].astype(np.int16),
            # (9) Stage 5 shapes (noshear)
            "e1": ns["e1_hat"].astype(np.float32),
            "e2": ns["e2_hat"].astype(np.float32),
            "rg_11": ns["R11"].astype(np.float32),
            "rg_22": ns["R22"].astype(np.float32),
            "rg_12": ns["R12"].astype(np.float32),
            "rg_21": ns["R21"].astype(np.float32),
            "s2n": ns["s2n_hat"].astype(np.float32),
            "snr_flux_err": ns["snr_flux_err_hat"].astype(np.float32),
            "t_ratio": ns["T_ratio"].astype(np.float32),
            "e_score": ns["e_score"].astype(np.float32),
            "w_score": ns["w_score"].astype(np.float32),
            "weight_des": ns["weight_des"].astype(np.float32),
            "niter": ns["niter"].astype(np.int16),
            "shape_flags": ns["mcal_flags"].astype(np.int16),
            # Internal metacal views on noshear arm for exact R_sel
            "s2n_mcal_1p": ns["s2n_1p"].astype(np.float32),
            "s2n_mcal_1m": ns["s2n_1m"].astype(np.float32),
            "s2n_mcal_2p": ns["s2n_2p"].astype(np.float32),
            "s2n_mcal_2m": ns["s2n_2m"].astype(np.float32),
            "snr_flux_err_mcal_1p": ns["snr_flux_err_1p"].astype(np.float32),
            "snr_flux_err_mcal_1m": ns["snr_flux_err_1m"].astype(np.float32),
            "snr_flux_err_mcal_2p": ns["snr_flux_err_2p"].astype(np.float32),
            "snr_flux_err_mcal_2m": ns["snr_flux_err_2m"].astype(np.float32),
            "t_ratio_mcal_1p": (ns["T_1p"] / np.maximum(ns["T_psf_reconv"], 1e-6)).astype(np.float32),
            "t_ratio_mcal_1m": (ns["T_1m"] / np.maximum(ns["T_psf_reconv"], 1e-6)).astype(np.float32),
            "t_ratio_mcal_2p": (ns["T_2p"] / np.maximum(ns["T_psf_reconv"], 1e-6)).astype(np.float32),
            "t_ratio_mcal_2m": (ns["T_2m"] / np.maximum(ns["T_psf_reconv"], 1e-6)).astype(np.float32),
        }

        # Per-band truth, survey conditions, and Stage 3 Tractor + GAaP columns
        for b in UNIONS_BANDS:
            row[f"mag_{b}"] = ns[f"mag_true_{b}"].astype(np.float32)
            row[f"extinction_{b}"] = ns[f"extinction_{b}"].astype(np.float32)
            row[f"fwhm_{b}"] = np.full(n, float(cond_meta["fwhm"][b]), dtype=np.float32)
            row[f"depth_{b}"] = np.full(n, float(cond_meta["depth"][b]), dtype=np.float32)
            row[f"sky_sigma_{b}"] = np.full(n, float(tile_img_ns.sky_rms[b]), dtype=np.float32)
            row[f"flux_{b}"] = ns[f"flux_hat_{b}"].astype(np.float32)
            row[f"fluxerr_{b}"] = ns[f"fluxerr_hat_{b}"].astype(np.float32)
            row[f"fluxerr_tot_{b}"] = ns[f"fluxerr_tot_{b}"].astype(np.float32)
            row[f"flux_gaap_{b}"] = ns[f"flux_gaap_{b}"].astype(np.float32)
            row[f"fluxerr_gaap_{b}"] = ns[f"fluxerr_gaap_{b}"].astype(np.float32)
            row[f"ok_{b}"] = ns[f"ok_{b}"].astype(bool)

        # Paired sheared-arm outputs (1p, 1m, 2p, 2m) on the same row!
        for arm in ("1p", "1m", "2p", "2m"):
            ad = arms_matched[f"{arm}{suf}"]
            row[f"detected_{arm}"] = ad["detected"].astype(bool)
            for b in UNIONS_BANDS:
                row[f"flux_{b}_{arm}"] = ad[f"flux_hat_{b}"].astype(np.float32)
            row[f"fracflux_r_{arm}"] = ad["fracflux_r"].astype(np.float32)
            row[f"rchisq_r_{arm}"] = ad["rchisq_r"].astype(np.float32)
            row[f"z_phot_{arm}"] = ad["z_phot"].astype(np.float32)
            row[f"tomo_bin_{arm}"] = ad["tomo_bin_hat"].astype(np.int16)
            row[f"z_phot_gaap_{arm}"] = ad["z_phot_gaap"].astype(np.float32)
            row[f"tomo_bin_gaap_{arm}"] = ad["tomo_bin_gaap"].astype(np.int16)
            row[f"e1_{arm}"] = ad["e1_hat"].astype(np.float32)
            row[f"e2_{arm}"] = ad["e2_hat"].astype(np.float32)
            row[f"rg_11_{arm}"] = ad["R11"].astype(np.float32)
            row[f"rg_22_{arm}"] = ad["R22"].astype(np.float32)
            row[f"s2n_{arm}"] = ad["s2n_hat"].astype(np.float32)
            row[f"snr_flux_err_{arm}"] = ad["snr_flux_err_hat"].astype(np.float32)
            row[f"t_ratio_{arm}"] = ad["T_ratio"].astype(np.float32)
            row[f"e_score_{arm}"] = ad["e_score"].astype(np.float32)
            row[f"w_score_{arm}"] = ad["w_score"].astype(np.float32)
            row[f"shape_flags_{arm}"] = ad["mcal_flags"].astype(np.int16)

        blocks.append(row)

    merged = {k: np.concatenate([b[k] for b in blocks], axis=0) for k in blocks[0]}
    return pa.table(merged)


def _update_manifest(oracle_dir: Path, entry: dict[str, Any]) -> None:
    manifest_path = oracle_dir / "manifest.json"
    # Shards of one dataset run as separate processes; serialize their manifest updates
    with open(oracle_dir / "manifest.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _update_manifest_locked(manifest_path, entry)


def _update_manifest_locked(manifest_path: Path, entry: dict[str, Any]) -> None:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text())
    else:
        data = {
            "schema_version": "1.0",
            "shear_step": SHEAR_STEP,
            "bands": list(UNIONS_BANDS),
            "zeropoints": dict(UNIONS_ZEROPOINTS),
            "tomo_bin_edges": list(UNIONS_TOMO_BIN_EDGES),
            "tiles": [],
        }
    tiles = [t for t in data["tiles"] if t["tile_id"] != entry["tile_id"]]
    tiles.append(entry)
    tiles.sort(key=lambda t: t["tile_id"])
    data["tiles"] = tiles
    data["n_tiles"] = len(tiles)
    data["n_train"] = sum(1 for t in tiles if t["split"] == "train")
    data["n_held_out"] = sum(1 for t in tiles if t["split"] == "held_out")
    data["n_rows_total"] = sum(int(t["n_rows"]) for t in tiles)
    manifest_path.write_text(json.dumps(data, indent=2))


def run_synthetic_oracle_tiles(
    specs: list[TileSpec],
    oracle_dir: Path,
    *,
    nx: int = 2048,
    ny: int = 2048,
    overwrite: bool = False,
    executor: Executor | None = None,
) -> None:
    """Run paired 5-arm (+rot90) 6-band 5-stage oracle tiles and stream each Parquet + manifest."""
    oracle_dir.mkdir(parents=True, exist_ok=True)

    def jobs():
        for idx, sp in enumerate(specs):
            out_path = oracle_dir / f"tile_{sp.tile_id}.parquet"
            if out_path.exists() and not overwrite:
                print(f"[{idx+1}/{len(specs)}] Skipping existing {out_path.name}")
                continue
            # Use synthetic numeric tile ID "187.XXX" for contract OBJECT_ID formatting
            num_tid = f"187.{sp.seed % 1000:03d}"
            cat = sample_multiband_tile(
                tile_id=num_tid,
                nx=nx,
                ny=ny,
                seed=sp.seed,
                gal_density_arcmin2=22.0,
                star_density_arcmin2=1.8,
                cluster_pair_fraction=sp.cluster_pair_fraction,
                include_faint_bg=(sp.faint_bg_density > 0.0),
                faint_bg_density_arcmin2=sp.faint_bg_density,
                bulge_disc=True,
            )
            cond = default_unions_band_conditions(
                tile_id=num_tid,
                seeing_r=sp.seeing_r,
                psf_g1_r=sp.psf_g1_r,
                psf_g2_r=sp.psf_g2_r,
                depth_shift_mag=sp.depth_shift_mag,
                zenith_deg=sp.zenith_deg,
                parallactic_rad=sp.parallactic_rad,
                cirrus_rms_r_ujy_arcsec2=sp.cirrus_rms,
                stray_light_amp_ujy_arcsec2=sp.stray_light_amp,
                psf_fit_noise_var=sp.psf_fit_noise_var,
                use_chromatic_psf=True,
            )
            cfg = SelfContainedConfig(
                detection_mode=sp.detection_mode,  # type: ignore[arg-type]
                counter_psf_strength=sp.counter_psf_strength,
                mit_chromatic_psf=sp.mit_chromatic_psf,
                mit_star_split=sp.mit_star_split,
                mit_matched_snr=sp.mit_matched_snr,
                mit_fixnoise=sp.mit_fixnoise,
                mit_homog_psf=sp.mit_homog_psf,
                mit_tractor_sky=sp.mit_tractor_sky,
            )
            arms = make_multiband_paired_arms(
                cat, dg=SHEAR_STEP, include_g2=True, include_rot90=True, shear_positions=False
            )
            yield PairedTileJob(
                arms,
                partial(_render_arm, cond=cond),
                cond=cond, ebv=float(np.mean(cat.ebv)), seed=sp.seed, cfg=cfg,
                tag=(idx, sp, out_path),
            )

    t0 = time.perf_counter()
    for job, arms_matched, tile_img_ns in stream_paired_arms_oracle(jobs(), executor):
        idx, sp, out_path = job.tag
        cond = job.cond
        cond_meta = {
            "fwhm": {b: cond.bands[b].seeing_fwhm for b in UNIONS_BANDS},
            "depth": {b: cond.bands[b].mag5_depth for b in UNIONS_BANDS},
            "cirrus_rms": sp.cirrus_rms,
            "stray_light_amp": sp.stray_light_amp,
            "psf_fit_noise_var": sp.psf_fit_noise_var,
        }
        tbl = _pack_paired_tile_table(
            tile_id=sp.tile_id,
            split=sp.split,
            bg_mode="synthetic",
            arms_matched=arms_matched,
            tile_img_ns=tile_img_ns,
            cond_meta=cond_meta,
            cfg=job.cfg,
            mit_matched_psf=sp.mit_matched_psf,
            zenith_deg=sp.zenith_deg,
            parallactic_rad=sp.parallactic_rad,
        )
        pq.write_table(tbl, out_path, compression="zstd")
        # Tiles are pipelined, so a tile's wall time is the interval since the previous tile landed
        dt = time.perf_counter() - t0
        t0 = time.perf_counter()

        ns_m = arms_matched["noshear"]
        wl = (
            ns_m["detected"] & (ns_m["object_type"] == 0)
            & (ns_m["mcal_flags"] == 0) & (ns_m["s2n_hat"] > 10.0) & (ns_m["T_ratio"] > 0.5)
        )
        entry = {
            "tile_id": sp.tile_id,
            "path": str(out_path),
            "split": sp.split,
            "bg_mode": "synthetic",
            "n_rows": int(tbl.num_rows),
            "n_cols": int(tbl.num_columns),
            "n_wl_rot0": int(np.sum(wl)),
            "wall_sec": round(dt, 2),
            "spec": asdict(sp),
        }
        _update_manifest(oracle_dir, entry)
        print(
            f"[{idx+1}/{len(specs)}] {sp.tile_id} ({sp.split:8s}) -> {tbl.num_rows:4d} rows "
            f"(WL={int(np.sum(wl)):3d}/arm), see={sp.seeing_r:.2f}\", c_psf={sp.counter_psf_strength:.2f}, "
            f"fix={sp.mit_fixnoise:.1f}, fbg={sp.faint_bg_density:.0f} [{dt:.1f}s; summed over arms: "
            + ", ".join(
                f"{k.split('_')[0]}={sum(a['timings_sec'][k] for a in arms_matched.values()):.1f}"
                for k in ("stage2_det", "stage3_tractor", "stage4_frostz", "stage5_shapes")
            )
            + "]"
        )


def _render_arm(aname: str, cat_a: Any, *, cond: MultibandTileConditions) -> MultibandTileImage:
    return render_multiband_tile(cat_a, cond, arm_name=aname)


def _inject_arm(aname: str, cat_a: Any, *, real_bg: MultibandTileImage, psf_mismatch_dT_over_T: float) -> MultibandTileImage:
    return inject_real_sky_balrog_6band(
        cat_a, real_bg, arm_name=aname, use_chromatic_psf=True, psf_mismatch_dT_over_T=psf_mismatch_dT_over_T
    )


def run_real_sky_balrog_tiles(
    oracle_dir: Path,
    real_tile_dir: Path,
    science_dir: Path,
    *,
    overwrite: bool = False,
    executor: Executor | None = None,
) -> dict[str, Any]:
    """Run real-sky 6-band UNIONS tile 187.257 Balrog across 4 patches (matched & mismatched PSF)."""
    oracle_dir.mkdir(parents=True, exist_ok=True)
    science_dir.mkdir(parents=True, exist_ok=True)

    patches = [
        # (tile_tag, split, x0, y0, seed, mit_matched_psf, dT_mismatch, mit_fixnoise, c_psf)
        ("real_187_257_p0_matched",    "train",    2000, 2000, 5001, 1.0, 0.00, 1.0, 0.60),
        ("real_187_257_p1_matched",    "train",    2000, 5000, 5002, 1.0, 0.00, 1.0, 0.60),
        ("real_187_257_p2_matched",    "held_out", 5000, 2000, 5003, 1.0, 0.00, 1.0, 0.60),
        ("real_187_257_p3_mismatched", "held_out", 5000, 5000, 5004, 0.0, 0.08, 1.0, 0.60),
        # Controlled matched vs mismatched pair on IDENTICAL patch p0 & seed 5001!
        ("real_187_257_p0_mismatched", "train",    2000, 2000, 5001, 0.0, 0.08, 1.0, 0.60),
    ]
    real_cache: dict[tuple[int, int], MultibandTileImage] = {}
    summary: dict[str, Any] = {"tile_id": "187.257", "patches": {}}

    for tag, split, x0, y0, seed, m_psf, dT_mis, m_fix, c_psf in patches:
        out_path = oracle_dir / f"tile_{tag}.parquet"
        if (x0, y0) not in real_cache:
            rb = load_real_unions_6band_patch(
                real_tile_dir, "187.257", x0=x0, y0=y0, size=2048
            )
            rb.metadata["correlated_noise_rho"] = 0.15
            real_cache[(x0, y0)] = rb
        real_bg = real_cache[(x0, y0)]
        if out_path.exists() and not overwrite:
            print(f"[real] Skipping existing {out_path.name}")
            continue
        t0 = time.perf_counter()
        # Sparse 14/arcmin^2 injection grid so injected sources probe real-sky blends without self-crowding
        cat = sample_multiband_tile(
            tile_id="187.257",
            nx=2048,
            ny=2048,
            seed=seed,
            gal_density_arcmin2=14.0,
            star_density_arcmin2=1.0,
            cluster_pair_fraction=0.0,
            include_faint_bg=False,
            bulge_disc=True,
        )
        cfg = SelfContainedConfig(
            detection_mode="option_a",
            counter_psf_strength=c_psf,
            mit_chromatic_psf=1.0,
            mit_star_split=1.0,
            mit_matched_snr=1.0,
            mit_fixnoise=m_fix,
            mit_homog_psf=0.0,
            mit_tractor_sky=0.0,
        )
        arms = make_multiband_paired_arms(
            cat, dg=SHEAR_STEP, include_g2=True, include_rot90=True, shear_positions=False
        )
        arms_matched, tile_img_ns = run_paired_arms_oracle(
            arms,
            partial(_inject_arm, real_bg=real_bg, psf_mismatch_dT_over_T=dT_mis),
            ebv=float(np.mean(cat.ebv)), seed=seed, cfg=cfg, executor=executor,
        )
        # Also record real-sky baseline neighbour separation for each injected galaxy!
        from scipy.spatial import cKDTree

        from narcissus.observe.shapepipe_oracle import run_stage2_detection

        det_real = run_stage2_detection(real_bg, cfg=cfg)
        if len(det_real.object_id) > 0:
            tree_r = cKDTree(np.column_stack([det_real.x0, det_real.y0]) * real_bg.pixel_scale)
            for aname, md in arms_matched.items():
                xy_i = np.column_stack([md["x_px"], md["y_px"]]) * real_bg.pixel_scale
                d_r, _ = tree_r.query(xy_i, k=1)
                md["r_near_arcsec"] = np.minimum(md["r_near_arcsec"], d_r.astype(np.float32))

        fwhm_map = {b: math.sqrt(real_bg.psf_T_arcsec2[b] * 4.0 * math.log(2.0)) for b in UNIONS_BANDS}
        depth_map = {
            b: float(
                UNIONS_ZEROPOINTS[b]
                - 2.5 * math.log10(max(5.0 * real_bg.sky_rms[b] / math.sqrt(float(np.sum(real_bg.psf_stamps[b] ** 2))), 1e-12))
            )
            for b in UNIONS_BANDS
        }
        cond_meta = {
            "fwhm": fwhm_map,
            "depth": depth_map,
            "cirrus_rms": 0.0,
            "stray_light_amp": 0.0,
            "psf_fit_noise_var": 0.0,
        }
        tbl = _pack_paired_tile_table(
            tile_id=tag,
            split=split,
            bg_mode="real",
            arms_matched=arms_matched,
            tile_img_ns=tile_img_ns,
            cond_meta=cond_meta,
            cfg=cfg,
            mit_matched_psf=m_psf,
            psf_mismatch_dT_over_T=dT_mis,
        )
        pq.write_table(tbl, out_path, compression="zstd")
        dt = time.perf_counter() - t0

        ns_m = arms_matched["noshear"]
        wl = ns_m["detected"] & (ns_m["object_type"] == 0) & (ns_m["mcal_flags"] == 0) & (ns_m["s2n_hat"] > 10.0) & (ns_m["T_ratio"] > 0.5)
        entry = {
            "tile_id": tag,
            "path": str(out_path),
            "split": split,
            "bg_mode": "real",
            "n_rows": int(tbl.num_rows),
            "n_cols": int(tbl.num_columns),
            "n_wl_rot0": int(np.sum(wl)),
            "wall_sec": round(dt, 2),
            "real_patch": {"x0": x0, "y0": y0, "dT_mismatch": dT_mis, "fwhm": fwhm_map, "depth": depth_map},
        }
        _update_manifest(oracle_dir, entry)
        summary["patches"][tag] = entry
        print(
            f"[real] {tag:28s} ({split:8s}) -> {tbl.num_rows:4d} rows (WL={int(np.sum(wl)):3d}/arm), "
            f"dT_mis={dT_mis:+.2f}, FWHM_r={fwhm_map['r']:.3f}\" [{dt:.1f}s]"
        )

    # Save a compact real vs synthetic 6-band cutout bundle for tapestry Figure 1!
    p0_bg = real_cache.get((2000, 2000)) or load_real_unions_6band_patch(real_tile_dir, "187.257", x0=2000, y0=2000, size=2048)
    syn_cat = sample_multiband_tile(tile_id="187.257", nx=512, ny=512, seed=4242, include_faint_bg=True)
    syn_cond = default_unions_band_conditions(
        tile_id="187.257",
        seeing_r=math.sqrt(p0_bg.psf_T_arcsec2["r"] * 4.0 * math.log(2.0)),
        psf_g1_r=p0_bg.psf_g["r"][0],
        psf_g2_r=p0_bg.psf_g["r"][1],
    )
    syn_img = render_multiband_tile(syn_cat, syn_cond, arm_name="noshear")
    cut_bundle = {}
    for b in UNIONS_BANDS:
        cut_bundle[f"real_{b}"] = p0_bg.images[b][768:1024, 768:1024]
        cut_bundle[f"real_rms_{b}"] = np.array([p0_bg.sky_rms[b]], dtype=np.float32)
        cut_bundle[f"syn_{b}"] = syn_img.images[b][128:384, 128:384]
        cut_bundle[f"syn_rms_{b}"] = np.array([syn_img.sky_rms[b]], dtype=np.float32)
        cut_bundle[f"real_psf_{b}"] = p0_bg.psf_stamps[b].astype(np.float32)
    np.savez_compressed(science_dir / "cutouts_6band_real_vs_syn.npz", **cut_bundle)
    (science_dir / "real_sky_balrog_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Controlled CRN A/B Science Experiments (Q1, Q2, All 6 Systematic+Mitigation Pairs)
# ---------------------------------------------------------------------------


def _jackknife_m_stats(tile_records: list[dict[str, np.ndarray]], *, mask_fn, dg: float = SHEAR_STEP) -> dict[str, float]:
    """Compute exact delete-one-tile jackknife `(m, m_err, R_g, R_sel, alpha, alpha_err, N)`."""
    n_t = len(tile_records)
    if n_t == 0:
        return {"m": float("nan"), "m_err": float("nan"), "n_gal": 0}

    # Accumulate per-tile numerator/denominator for ratio estimator m = (sum de / (2*dg) / sum R_tot) - 1
    tile_de = np.zeros(n_t, dtype=np.float64)
    tile_rg = np.zeros(n_t, dtype=np.float64)
    tile_rs = np.zeros(n_t, dtype=np.float64)
    tile_cnt = np.zeros(n_t, dtype=np.float64)
    tile_alp_num = np.zeros(n_t, dtype=np.float64)
    tile_alp_den = np.zeros(n_t, dtype=np.float64)

    for it, rec in enumerate(tile_records):
        rtot_tile_acc = []
        for suf in ("", "_rot90"):
            if f"noshear{suf}" not in rec:
                continue
            ns = rec[f"noshear{suf}"]
            p1 = rec[f"1p{suf}"]
            m1 = rec[f"1m{suf}"]
            sel_n = mask_fn(ns, "noshear")
            sel_p = mask_fn(p1, "noshear")
            sel_m = mask_fn(m1, "noshear")
            sel_1p = mask_fn(ns, "1p")
            sel_1m = mask_fn(ns, "1m")
            if np.sum(sel_n) < 2 or np.sum(sel_p) < 2 or np.sum(sel_m) < 2:
                continue
            cnt = float(np.sum(sel_n))
            mean_ep = float(np.mean(p1["e1_hat"][sel_p]))
            mean_em = float(np.mean(m1["e1_hat"][sel_m]))
            rg = float(np.mean(ns["R11"][sel_n]))
            rs = (
                float(np.mean(ns["e1_hat"][sel_1p])) - float(np.mean(ns["e1_hat"][sel_1m]))
                if (np.sum(sel_1p) > 0 and np.sum(sel_1m) > 0)
                else 0.0
            ) / (2.0 * 0.01)
            tile_de[it] += cnt * (mean_ep - mean_em) / (2.0 * dg)
            tile_rg[it] += cnt * rg
            tile_rs[it] += cnt * rs
            tile_cnt[it] += cnt
            rtot_tile_acc.append(max(rg + rs, 0.1))

        # Exact rot90-paired shape-noise-cancelled PSF leakage alpha!
        if "noshear" in rec and "noshear_rot90" in rec and rtot_tile_acc:
            n0, n9 = rec["noshear"], rec["noshear_rot90"]
            s_both = mask_fn(n0, "noshear") & mask_fn(n9, "noshear")
            if np.sum(s_both) >= 2:
                e1_avg = 0.5 * (n0["e1_hat"][s_both] + n9["e1_hat"][s_both])
                e2_avg = 0.5 * (n0["e2_hat"][s_both] + n9["e2_hat"][s_both])
                gp1 = n0["g1_psf_orig"][s_both]
                gp2 = n0["g2_psf_orig"][s_both]
                r_use = float(np.mean(rtot_tile_acc))
                tile_alp_num[it] += float(np.sum(e1_avg * gp1 + e2_avg * gp2))
                tile_alp_den[it] += float(np.sum((gp1 * gp1 + gp2 * gp2) * r_use))

    tot_cnt = float(np.sum(tile_cnt))
    if tot_cnt < 10:
        return {"m": float("nan"), "m_err": float("nan"), "n_gal": int(tot_cnt)}

    def _eval_from_sums(s_de, s_rg, s_rs, s_an, s_ad, s_c):
        rtot = (s_rg + s_rs) / max(s_c, 1.0)
        m_v = (s_de / max(s_rg + s_rs, 1e-12)) - 1.0
        alp = s_an / max(s_ad, 1e-12) if s_ad > 1e-10 else float("nan")
        return m_v, s_rg / max(s_c, 1.0), s_rs / max(s_c, 1.0), rtot, alp

    m0, rg0, rs0, rtot0, alp0 = _eval_from_sums(
        tile_de.sum(), tile_rg.sum(), tile_rs.sum(), tile_alp_num.sum(), tile_alp_den.sum(), tot_cnt
    )
    if n_t >= 3:
        jk_m, jk_a = [], []
        for it in range(n_t):
            if tile_cnt[it] <= 0:
                continue
            mv, _, _, _, av = _eval_from_sums(
                tile_de.sum() - tile_de[it],
                tile_rg.sum() - tile_rg[it],
                tile_rs.sum() - tile_rs[it],
                tile_alp_num.sum() - tile_alp_num[it],
                tile_alp_den.sum() - tile_alp_den[it],
                tot_cnt - tile_cnt[it],
            )
            jk_m.append(mv)
            if np.isfinite(av):
                jk_a.append(av)
        k_j = len(jk_m)
        m_err = math.sqrt((k_j - 1) / k_j * float(np.sum((np.asarray(jk_m) - np.mean(jk_m)) ** 2))) if k_j >= 2 else float("nan")
        a_err = math.sqrt((len(jk_a) - 1) / len(jk_a) * float(np.sum((np.asarray(jk_a) - np.mean(jk_a)) ** 2))) if len(jk_a) >= 2 else float("nan")
    else:
        m_err = float("nan")
        a_err = float("nan")

    return {
        "m": float(m0),
        "m_err": float(m_err),
        "R_g": float(rg0),
        "R_sel": float(rs0),
        "R_tot": float(rtot0),
        "alpha": float(alp0),
        "alpha_err": float(a_err),
        "n_gal": int(tot_cnt),
    }


def _wl_mask(d: dict[str, np.ndarray], view: str = "noshear", *, snr_col: str = "s2n", snr_min: float = 10.0, t_min: float = 0.5, extra: np.ndarray | None = None) -> np.ndarray:
    s_key = f"{snr_col}_hat" if view == "noshear" else f"{snr_col}_{view}"
    if view == "noshear":
        t_rat = d["T_ratio"]
    else:
        t_rat = d[f"T_{view}"] / np.maximum(d["T_psf_reconv"], 1e-6)
    m = (
        d["detected"]
        & (d["object_type"] == 0)
        & (d["mcal_flags"] == 0)
        & np.isfinite(d["e1_hat"])
        & np.isfinite(d[s_key])
        & (d[s_key] > snr_min)
        & (t_rat > t_min)
    )
    if extra is not None:
        m = m & extra
    return m


def run_science_ab_suite(science_dir: Path, *, which: tuple[str, ...] = ("exp1", "exp2", "exp3"), n_exp1_tiles: int = 8) -> dict[str, Any]:
    """Run controlled CRN A/B science experiments (Q1, Q2, Faint-BG Balrog, 6 Mitigation Pairs)."""
    science_dir.mkdir(parents=True, exist_ok=True)
    summary_path = science_dir / "science_ab_summary.json"
    out: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    # ------------------------------------------------------------------
    # EXP 1 (Q1 + Pair 3): Option A counter_psf_strength sweep vs Baseline
    # + sheared-arm detection response decomposition (rendered ONCE per tile!)
    # ------------------------------------------------------------------
    if "exp1" in which:
        print(f"\n=== EXP 1: Option A counter_psf_strength sweep vs Baseline + Detection Response ({n_exp1_tiles} tiles) ===")
        t0 = time.perf_counter()
        exp1_configs: dict[str, tuple[SelfContainedConfig, bool]] = {
            "baseline_sheared":   (SelfContainedConfig(detection_mode="baseline", mit_fixnoise=1.0), True),
            "baseline_fixeddet":  (SelfContainedConfig(detection_mode="baseline", mit_fixnoise=1.0), False),
            "optA_lam0.00":       (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.00, mit_fixnoise=1.0), True),
            "optA_lam0.30":       (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.30, mit_fixnoise=1.0), True),
            "optA_lam0.60":       (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.60, mit_fixnoise=1.0), True),
            "optA_lam0.60_fix":   (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.60, mit_fixnoise=1.0), False),
            "optA_lam0.90":       (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.90, mit_fixnoise=1.0), True),
            "optA_lam1.00":       (SelfContainedConfig(detection_mode="option_a", counter_psf_strength=1.00, mit_fixnoise=1.0), True),
        }
        exp1_recs: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in exp1_configs}

        for ti_idx in range(n_exp1_tiles):
            sd = 3000 + ti_idx
            sign_g = 1.0 if (ti_idx % 2 == 0) else -1.0
            cat = sample_multiband_tile(
                tile_id=f"187.{300+ti_idx:03d}", nx=2048, ny=2048, seed=sd,
                gal_density_arcmin2=22.0, cluster_pair_fraction=0.25, include_faint_bg=True,
            )
            cond = default_unions_band_conditions(
                tile_id=f"187.{300+ti_idx:03d}",
                seeing_r=0.62 + 0.03 * (ti_idx % 5),
                psf_g1_r=sign_g * 0.038,
                psf_g2_r=-sign_g * 0.024,
                zenith_deg=32.0,
            )
            arms = make_multiband_paired_arms(cat, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=False)
            rendered = {an: render_multiband_tile(ca, cond, arm_name=an) for an, ca in arms.items()}
            ebv_m = float(np.mean(cat.ebv))

            ns_cache: dict[tuple[str, float, str], Any] = {}
            for cname, (cfg_c, det_sheared) in exp1_configs.items():
                rec: dict[str, np.ndarray] = {}
                fixed_d = {}
                for an in ["noshear", "noshear_rot90", "1p", "1m", "1p_rot90", "1m_rot90"]:
                    ref_k = "noshear_rot90" if an.endswith("_rot90") else "noshear"
                    ckey = (cfg_c.detection_mode, float(cfg_c.counter_psf_strength), an)
                    if an.startswith("noshear") and ckey in ns_cache:
                        r5 = ns_cache[ckey]
                    else:
                        fdet = None if (det_sheared or an.startswith("noshear")) else fixed_d[ref_k]
                        r5 = run_five_stage_oracle(rendered[an], cond=cond, ebv=ebv_m, fixed_det=fdet, seed=sd, cfg=cfg_c)
                        if an.startswith("noshear"):
                            ns_cache[ckey] = r5
                    if an.startswith("noshear"):
                        fixed_d[an] = r5.stage2
                    rec[an] = match_oracle_to_truth(arms[an], r5)
                exp1_recs[cname].append(rec)
            print(f"  EXP 1 tile {ti_idx+1}/{n_exp1_tiles} complete ({time.perf_counter()-t0:.1f}s elapsed)")

        exp1_summary: dict[str, Any] = {}
        for cname, recs in exp1_recs.items():
            g_all = _jackknife_m_stats(recs, mask_fn=lambda d, v: _wl_mask(d, v))
            g_close = _jackknife_m_stats(recs, mask_fn=lambda d, v: _wl_mask(d, v, extra=(d["r_near_arcsec"] < 1.5)))
            g_t3 = _jackknife_m_stats(recs, mask_fn=lambda d, v: _wl_mask(d, v, extra=(d["T_ratio"] > 3.0) | (d["r_near_arcsec"] < 2.0)))
            g_faint = _jackknife_m_stats(recs, mask_fn=lambda d, v: _wl_mask(d, v, snr_min=7.0, extra=(d["s2n_hat"] < 10.0)))
            bins = {}
            for tb in range(4):
                bins[f"bin{tb+1}"] = _jackknife_m_stats(recs, mask_fn=lambda d, v, b=tb: _wl_mask(d, v, extra=(d["tomo_bin_hat"] == b)))
            exp1_summary[cname] = {
                "global": g_all, "close_pair_1p5": g_close, "large_T_or_pair": g_t3, "faint_snr7_10": g_faint, "tomo_bins": bins
            }
            print(
                f"  {cname:18s}: m={g_all['m']*1e3:+6.1f}±{g_all['m_err']*1e3:4.1f}e-3, "
                f"alpha_all={g_all['alpha']:+.4f}±{g_all['alpha_err']:.4f}, "
                f"alpha_pair={g_t3['alpha']:+.4f}±{g_t3['alpha_err']:.4f}, "
                f"m_close={g_close['m']*1e3:+6.1f}e-3"
            )
        out["exp1_option_a_vs_baseline"] = exp1_summary
        summary_path.write_text(json.dumps(out, indent=2))
        print(f"  [checkpoint] Saved EXP 1 -> {summary_path}")

    # ------------------------------------------------------------------
    # EXP 2 (Q2 + Pair 5): Controlled Faint Undetected Background A/B Test
    # (12 tiles, identical primary galaxies & sky noise, faint_bg ON vs OFF!)
    # ------------------------------------------------------------------
    if "exp2" in which:
        print("\n=== EXP 2: Controlled Faint Undetected Background A/B (r=24.5-27.5, 12 tiles) ===")
        t1 = time.perf_counter()
        cfg_std = SelfContainedConfig(detection_mode="option_a", counter_psf_strength=0.60, mit_fixnoise=1.0)
        fbg_recs: dict[str, list[dict[str, np.ndarray]]] = {"faint_bg_off": [], "faint_bg_on": []}

        from narcissus.contracts import TruthCatalog
        from narcissus.images.sampling import MultibandTruthCatalog

        for ti_idx in range(12):
            sd = 4000 + ti_idx
            cond = default_unions_band_conditions(
                tile_id=f"187.{400+ti_idx:03d}", seeing_r=0.68, psf_g1_r=0.015, psf_g2_r=-0.010,
            )
            cat_on = sample_multiband_tile(
                tile_id=f"187.{400+ti_idx:03d}", nx=2048, ny=2048, seed=sd,
                gal_density_arcmin2=22.0, cluster_pair_fraction=0.22,
                include_faint_bg=True, faint_bg_density_arcmin2=110.0,
            )
            prim_mask = ~cat_on.is_faint_bg
            tbl_off = cat_on.truth.table.filter(pa.array(prim_mask))
            cat_off = MultibandTruthCatalog(
                truth=TruthCatalog(table=tbl_off, metadata=cat_on.truth.metadata),
                tile_id=cat_on.tile_id, pixel_scale=cat_on.pixel_scale, nx=cat_on.nx, ny=cat_on.ny,
                x_px=cat_on.x_px[prim_mask], y_px=cat_on.y_px[prim_mask],
                sed_weights=cat_on.sed_weights[prim_mask], b_ln_true=cat_on.b_ln_true[prim_mask],
                v_dcr_true=cat_on.v_dcr_true[prim_mask], ebv=cat_on.ebv[prim_mask],
                extinction=cat_on.extinction[prim_mask], bulge_flux_nmgy=cat_on.bulge_flux_nmgy[prim_mask],
                disc_flux_nmgy=cat_on.disc_flux_nmgy[prim_mask], is_faint_bg=cat_on.is_faint_bg[prim_mask],
                population_type=cat_on.population_type[prim_mask], r_near_arcsec=cat_on.r_near_arcsec[prim_mask],
                f_near_ratio=cat_on.f_near_ratio[prim_mask], n_blend_1p5=cat_on.n_blend_1p5[prim_mask],
                n_blend_3p0=cat_on.n_blend_3p0[prim_mask], faint_bg_sb_r=np.zeros(int(prim_mask.sum()), dtype=np.float32),
                dcolor_near_gr=cat_on.dcolor_near_gr[prim_mask],
            )
            ebv_m = float(np.mean(cat_on.ebv))
            for key, cat_use in [("faint_bg_off", cat_off), ("faint_bg_on", cat_on)]:
                arms = make_multiband_paired_arms(cat_use, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=False)
                rec = {}
                for an in ["noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90"]:
                    ti = render_multiband_tile(arms[an], cond, arm_name=an)
                    r5 = run_five_stage_oracle(ti, cond=cond, ebv=ebv_m, seed=sd, cfg=cfg_std)
                    rec[an] = match_oracle_to_truth(arms[an], r5)
                fbg_recs[key].append(rec)
            if (ti_idx + 1) % 3 == 0:
                print(f"  EXP 2 tile {ti_idx+1}/12 complete ({time.perf_counter()-t1:.1f}s elapsed)")

        exp2_summary: dict[str, Any] = {}
        regimes = {
            "all_wl": lambda d, v: _wl_mask(d, v),
            "close_r_lt_1p5": lambda d, v: _wl_mask(d, v, extra=(d["r_near_arcsec"] < 1.5)),
            "isolated_r_ge_1p5": lambda d, v: _wl_mask(d, v, extra=(d["r_near_arcsec"] >= 1.5)),
            "faint_compact": lambda d, v: _wl_mask(d, v, extra=(d["mag_true_r"] >= 23.0) & (d["hlr_true"] < 0.30)),
            "bright_resolved": lambda d, v: _wl_mask(d, v, extra=(d["mag_true_r"] < 23.0) & (d["hlr_true"] >= 0.30)),
        }
        for key, recs in fbg_recs.items():
            exp2_summary[key] = {rname: _jackknife_m_stats(recs, mask_fn=fn) for rname, fn in regimes.items()}
        print("  Faint-BG A/B summary (m in 10^-3):")
        for rname in regimes:
            a = exp2_summary["faint_bg_off"][rname]
            b = exp2_summary["faint_bg_on"][rname]
            print(
                f"    {rname:18s}: OFF={a['m']*1e3:+6.1f}±{a['m_err']*1e3:4.1f}, "
                f"ON={b['m']*1e3:+6.1f}±{b['m_err']*1e3:4.1f}, delta={(b['m']-a['m'])*1e3:+6.1f}e-3 (N={b['n_gal']})"
            )
        out["exp2_faint_bg_ab"] = exp2_summary
        summary_path.write_text(json.dumps(out, indent=2))
        print(f"  [checkpoint] Saved EXP 2 -> {summary_path}")

    # ------------------------------------------------------------------
    # EXP 3 (Q2 + Pairs 1, 2, 4, 5, 6): Controlled Mitigation Pair Toggles
    # + Shear-Through-Flux Tomographic Response (Tractor vs GAaP -> frostz)
    # ------------------------------------------------------------------
    if "exp3" in which:
        print("\n=== EXP 3: Controlled 6-Pair Mitigation Toggles & Shear-Through-Flux Tomo Response (8 tiles) ===")
        t2 = time.perf_counter()
        mit_configs = {
            "pair1_achromatic":    SelfContainedConfig(mit_chromatic_psf=0.0, mit_star_split=1.0, mit_fixnoise=1.0, mit_tractor_sky=0.0),
            "pair1_chromatic":     SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=1.0, mit_fixnoise=1.0, mit_tractor_sky=0.0),
            "pair2_no_starsplit":  SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=0.0, mit_fixnoise=1.0, mit_tractor_sky=0.0),
            "pair5_nosym":         SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=1.0, mit_fixnoise=0.0, mit_tractor_sky=0.0),
            "pair5_fusion":        SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=1.0, mit_fixnoise=0.5, mit_tractor_sky=0.0),
            "pair5_homog_psf":     SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=1.0, mit_fixnoise=1.0, mit_homog_psf=1.0, mit_tractor_sky=0.0),
            "pair6_sky_mitigated": SelfContainedConfig(mit_chromatic_psf=1.0, mit_star_split=1.0, mit_fixnoise=1.0, mit_tractor_sky=1.0),
        }
        exp3_recs: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in mit_configs}
        exp3_seeing: list[float] = []

        from narcissus.observe.shapepipe_oracle import (
            FiveStageResult,
            run_stage5_shapes,
        )

        for ti_idx in range(8):
            sd = 6000 + ti_idx
            see_r = 0.56 if (ti_idx % 2 == 0) else 0.92
            exp3_seeing.append(see_r)
            cat = sample_multiband_tile(
                tile_id=f"187.{600+ti_idx:03d}", nx=2048, ny=2048, seed=sd,
                gal_density_arcmin2=22.0, cluster_pair_fraction=0.25, include_faint_bg=True,
            )
            cond = default_unions_band_conditions(
                tile_id=f"187.{600+ti_idx:03d}",
                seeing_r=see_r,
                psf_g1_r=0.030 * (1.0 if ti_idx % 4 < 2 else -1.0),
                psf_g2_r=-0.020,
                zenith_deg=42.0,
                parallactic_rad=0.25,
                cirrus_rms_r_ujy_arcsec2=0.10,
                stray_light_amp_ujy_arcsec2=0.18,
                psf_fit_noise_var=4.5e-5,
                use_chromatic_psf=True,
            )
            arms = make_multiband_paired_arms(cat, dg=SHEAR_STEP, include_g2=False, include_rot90=True, shear_positions=False)
            rendered = {an: render_multiband_tile(ca, cond, arm_name=an) for an, ca in arms.items()}
            ebv_m = float(np.mean(cat.ebv))
            base_res_by_arm: dict[str, FiveStageResult] = {}
            for cname, cfg_c in mit_configs.items():
                rec = {}
                is_sky_diff = (cfg_c.mit_tractor_sky != mit_configs["pair1_chromatic"].mit_tractor_sky)
                for an in ["noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90"]:
                    if is_sky_diff or an not in base_res_by_arm:
                        r5 = run_five_stage_oracle(rendered[an], cond=cond, ebv=ebv_m, seed=sd, cfg=cfg_c)
                        if not is_sky_diff and an not in base_res_by_arm:
                            base_res_by_arm[an] = r5
                    else:
                        rb = base_res_by_arm[an]
                        sh = run_stage5_shapes(rendered[an], rb.stage2, rb.stage4, cond=cond, seed=sd, cfg=cfg_c)
                        r5 = FiveStageResult(
                            tile_id=rb.tile_id, arm_name=rb.arm_name,
                            stage2=rb.stage2, stage3=rb.stage3, stage4=rb.stage4, stage5=sh,
                            timings_sec=rb.timings_sec,
                        )
                    rec[an] = match_oracle_to_truth(arms[an], r5)
                exp3_recs[cname].append(rec)
            print(f"  EXP 3 tile {ti_idx+1}/8 complete (see={see_r:.2f}\", {time.perf_counter()-t2:.1f}s elapsed)")

        exp3_summary: dict[str, Any] = {"mitigations": {}}
        for cname, recs in exp3_recs.items():
            st_all = _jackknife_m_stats(recs, mask_fn=lambda d, v: _wl_mask(d, v))
            st_good = _jackknife_m_stats([recs[i] for i in range(0, 8, 2)], mask_fn=lambda d, v: _wl_mask(d, v))
            st_poor = _jackknife_m_stats([recs[i] for i in range(1, 8, 2)], mask_fn=lambda d, v: _wl_mask(d, v))
            d_alpha_dlnfwhm = (st_poor["alpha"] - st_good["alpha"]) / math.log(0.92 / 0.56)
            exp3_summary["mitigations"][cname] = {
                "all": st_all,
                "good_seeing_0p56": st_good,
                "poor_seeing_0p92": st_poor,
                "d_alpha_dlnFWHM": float(d_alpha_dlnfwhm),
            }
            print(
                f"  {cname:22s}: m={st_all['m']*1e3:+6.1f}±{st_all['m_err']*1e3:4.1f}e-3, "
                f"alpha={st_all['alpha']:+.4f}±{st_all['alpha_err']:.4f}, d_alpha/dlnFWHM={d_alpha_dlnfwhm:+.3f}"
            )

        c_ref = exp3_recs["pair1_chromatic"]
        p4_fe = _jackknife_m_stats(c_ref, mask_fn=lambda d, v: _wl_mask(d, v, snr_col="snr_flux_err", snr_min=10.0, extra=(d["s2n_hat"] < 15.0)))
        p4_mf = _jackknife_m_stats(c_ref, mask_fn=lambda d, v: _wl_mask(d, v, snr_col="s2n", snr_min=10.0, extra=(d["s2n_hat"] < 15.0)))
        exp3_summary["pair4_snr_selection_low_sn"] = {"snr_flux_err_cut": p4_fe, "matched_filter_s2n_cut": p4_mf}

        def _photoz_and_tomo_metrics(recs_list: list[dict[str, np.ndarray]]) -> dict[str, Any]:
            z_t, zp_tr, zp_ga, gr_t, gr_tr, gr_ga, ff_r, dc_nb, r_nb, s_i = [], [], [], [], [], [], [], [], [], []
            tb_n_tr, tb_p_tr, tb_m_tr, e1_n_l = [], [], [], []
            tb_n_ga, tb_p_ga, tb_m_ga = [], [], []
            for rec in recs_list:
                for suf in ("", "_rot90"):
                    ns, p1, m1 = rec[f"noshear{suf}"], rec[f"1p{suf}"], rec[f"1m{suf}"]
                    ok = _wl_mask(ns, "noshear") & np.isfinite(ns["z_phot"]) & np.isfinite(ns["z_phot_gaap"])
                    if not np.any(ok):
                        continue
                    z_t.append(ns["z_true"][ok])
                    zp_tr.append(ns["z_phot"][ok])
                    zp_ga.append(ns["z_phot_gaap"][ok])
                    gr_t.append(ns["mag_true_g"][ok] - ns["mag_true_r"][ok])
                    gr_tr.append(-2.5 * np.log10(np.maximum(ns["flux_hat_g"][ok], 1e-6) / np.maximum(ns["flux_hat_r"][ok], 1e-6)))
                    gr_ga.append(-2.5 * np.log10(np.maximum(ns["flux_gaap_g"][ok], 1e-6) / np.maximum(ns["flux_gaap_r"][ok], 1e-6)))
                    ff_r.append(ns["fracflux_r"][ok])
                    dc_nb.append(ns["dcolor_near_gr"][ok])
                    r_nb.append(ns["r_near_arcsec"][ok])
                    s_i.append(ns["skysig_i"][ok])
                    tb_n_tr.append(ns["tomo_bin_hat"][ok])
                    tb_p_tr.append(p1["tomo_bin_hat"][ok])
                    tb_m_tr.append(m1["tomo_bin_hat"][ok])
                    tb_n_ga.append(ns["tomo_bin_gaap"][ok])
                    tb_p_ga.append(p1["tomo_bin_gaap"][ok])
                    tb_m_ga.append(m1["tomo_bin_gaap"][ok])
                    e1_n_l.append(ns["e1_hat"][ok])

            z_t = np.concatenate(z_t)
            zp_tr = np.concatenate(zp_tr)
            zp_ga = np.concatenate(zp_ga)
            gr_t = np.concatenate(gr_t)
            gr_tr = np.concatenate(gr_tr)
            gr_ga = np.concatenate(gr_ga)
            ff_r = np.concatenate(ff_r)
            dc_nb = np.concatenate(dc_nb)
            r_nb = np.concatenate(r_nb)
            s_i = np.concatenate(s_i)
            tb_n_tr, tb_p_tr, tb_m_tr = np.concatenate(tb_n_tr), np.concatenate(tb_p_tr), np.concatenate(tb_m_tr)
            tb_n_ga, tb_p_ga, tb_m_ga = np.concatenate(tb_n_ga), np.concatenate(tb_p_ga), np.concatenate(tb_m_ga)
            e1_n = np.concatenate(e1_n_l)

            def _zstats(zp, mask):
                if np.sum(mask) < 5:
                    return {"n": 0}
                dz = (zp[mask] - z_t[mask]) / (1.0 + z_t[mask])
                return {
                    "n": int(np.sum(mask)),
                    "bias": float(np.median(dz)),
                    "nmad": float(1.4826 * np.median(np.abs(dz - np.median(dz)))),
                    "outlier_frac": float(np.mean(np.abs(dz) > 0.15)),
                }

            blend_diff = (ff_r > 0.15) & (dc_nb > 0.35)
            iso_m = (r_nb > 2.5)
            mig_tr = float(np.mean((tb_p_tr != tb_m_tr) & (tb_n_tr >= 0)))
            mig_ga = float(np.mean((tb_p_ga != tb_m_ga) & (tb_n_ga >= 0)))
            tomo_resp = {}
            for b in range(4):
                in_p = (tb_p_tr == b)
                in_m = (tb_m_tr == b)
                in_n = (tb_n_tr == b)
                rsel_tomo = (
                    (float(np.mean(e1_n[in_p])) - float(np.mean(e1_n[in_m]))) / (2.0 * SHEAR_STEP)
                    if (np.sum(in_p) > 5 and np.sum(in_m) > 5)
                    else float("nan")
                )
                dz_bar = (
                    float(np.mean(z_t[in_p]) - np.mean(z_t[in_m]))
                    if (np.sum(in_p) > 5 and np.sum(in_m) > 5)
                    else float("nan")
                )
                tomo_resp[f"bin{b+1}"] = {
                    "n": int(np.sum(in_n)),
                    "z_true_mean": float(np.mean(z_t[in_n])) if np.sum(in_n) > 0 else float("nan"),
                    "R_sel_tomo": rsel_tomo,
                    "delta_zbar_1p_1m": dz_bar,
                    "mig_frac_bin": float(np.mean((tb_p_tr[in_n] != tb_m_tr[in_n]))) if np.sum(in_n) > 0 else float("nan"),
                }

            return {
                "n_wl": int(len(z_t)),
                "z_lt_1p2_tractor": _zstats(zp_tr, z_t < 1.2),
                "z_lt_1p2_gaap": _zstats(zp_ga, z_t < 1.2),
                "all_z_tractor": _zstats(zp_tr, np.ones_like(z_t, dtype=bool)),
                "all_z_gaap": _zstats(zp_ga, np.ones_like(z_t, dtype=bool)),
                "blend_diff_color": {
                    "n": int(np.sum(blend_diff)),
                    "gr_mad_tractor": float(1.4826 * np.median(np.abs(gr_tr[blend_diff] - gr_t[blend_diff]))) if np.sum(blend_diff) > 5 else float("nan"),
                    "gr_mad_gaap": float(1.4826 * np.median(np.abs(gr_ga[blend_diff] - gr_t[blend_diff]))) if np.sum(blend_diff) > 5 else float("nan"),
                    "z_tractor": _zstats(zp_tr, blend_diff),
                    "z_gaap": _zstats(zp_ga, blend_diff),
                },
                "isolated_color": {
                    "n": int(np.sum(iso_m)),
                    "gr_mad_tractor": float(1.4826 * np.median(np.abs(gr_tr[iso_m] - gr_t[iso_m]))) if np.sum(iso_m) > 5 else float("nan"),
                    "gr_mad_gaap": float(1.4826 * np.median(np.abs(gr_ga[iso_m] - gr_t[iso_m]))) if np.sum(iso_m) > 5 else float("nan"),
                },
                "median_abs_skysig_i": float(np.median(np.abs(s_i))),
                "tomo_migration_frac_tractor": mig_tr,
                "tomo_migration_frac_gaap": mig_ga,
                "tomo_shear_response": tomo_resp,
            }

        exp3_summary["pair6_phot_unmitigated"] = _photoz_and_tomo_metrics(exp3_recs["pair1_chromatic"])
        exp3_summary["pair6_phot_sky_mitigated"] = _photoz_and_tomo_metrics(exp3_recs["pair6_sky_mitigated"])
        out["exp3_mitigations_and_q2_tomo"] = exp3_summary
        summary_path.write_text(json.dumps(out, indent=2))
        print(f"  [checkpoint] Saved EXP 3 -> {summary_path}")

    print(f"\n[science_ab] Saved full results -> {summary_path}")
    return out


def _cpu_only_worker() -> None:
    """Keep Stage 2 worker processes off the GPU."""
    os.environ["JAX_PLATFORMS"] = "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pillar 4 6-band ShapePipe GPU pixel oracle runner.")
    parser.add_argument(
        "--mode",
        choices=("pilot", "full", "real_balrog", "science_ab", "exp2_exp3", "exp1"),
        required=True,
    )
    parser.add_argument("--oracle-dir", type=Path, default=DEFAULT_ORACLE_DIR)
    parser.add_argument("--science-dir", type=Path, default=DEFAULT_SCIENCE_DIR)
    parser.add_argument("--real-tile-dir", type=Path, default=DEFAULT_REAL_TILE_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--shard", default="0/1",
        help="run synthetic tiles i::k as 'i/k'; run k shards as separate processes to share one GPU",
    )
    parser.add_argument(
        "--workers", type=int, default=len(os.sched_getaffinity(0)) - 1,
        help="Stage 2 detection processes (one per spare core; 0 = one background thread)",
    )
    args = parser.parse_args()
    executor = (
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_cpu_only_worker)
        if args.workers > 0 else None
    )

    i_shard, n_shard = (int(v) for v in args.shard.split("/"))
    if args.mode in ("pilot", "full"):
        specs = build_synthetic_tile_specs(40)[: 8 if args.mode == "pilot" else 40][i_shard::n_shard]
        run_synthetic_oracle_tiles(specs, args.oracle_dir, overwrite=args.overwrite, executor=executor)
    elif args.mode == "real_balrog":
        run_real_sky_balrog_tiles(
            args.oracle_dir, args.real_tile_dir, args.science_dir, overwrite=args.overwrite, executor=executor
        )
    elif args.mode == "science_ab":
        run_science_ab_suite(args.science_dir)
    elif args.mode == "exp2_exp3":
        run_science_ab_suite(args.science_dir, which=("exp2", "exp3"))
    elif args.mode == "exp1":
        run_science_ab_suite(args.science_dir, which=("exp1",), n_exp1_tiles=6)


if __name__ == "__main__":
    main()
