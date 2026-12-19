"""Verify exact reproduction of dark-rc2 (SCORE.json & dark_rc2_escore_summary.json)
and Balrog (combined40_summary.json) targets using the single referee scorer.
"""

from __future__ import annotations

import json
from pathlib import Path

from .baselines import (
    fit_des_table,
    fit_escore_table,
    make_cell_iv_candidate,
    make_des_candidate,
    make_escore_candidate,
)
from .schema import CACHE_DIR, Z_BIN_NAMES
from .scorer import compare_candidates, score_candidate
from .split import tiles_for_split

SCORE_JSON = Path("/mnt/cail/unions-kit/03-dark-rc2/SCORE.json")
ESCORE_JSON = Path(
    "/mnt/cail/unions-kit/04-3x2pt-real-sys/products/dark_rc2_escore_summary.json"
)
COMBINED40_JSON = Path(
    "/mnt/cail/unions-kit/02-balrog-v210-rc2/results/combined40_summary.json"
)


def main() -> None:
    score_ref = json.loads(SCORE_JSON.read_text())
    escore_ref = json.loads(ESCORE_JSON.read_text())
    balrog_ref = json.loads(COMBINED40_JSON.read_text())

    all_tiles = tiles_for_split("all")
    train_tiles = tiles_for_split("train")

    print(
        "=== 1. DARK-RC2 400-TILE RELEASE REPRODUCTION (tile-JK for SCORE.json err match) ===",
        flush=True,
    )
    des_all = fit_des_table("dark_rc2", all_tiles, cache_dir=CACHE_DIR)
    cand_rel_all = make_des_candidate(des_all, name="release_all400")
    res_rel_tilejk = score_candidate(
        cand_rel_all,
        dataset="dark_rc2",
        split="all",
        name="release_all400",
        jk_unit="tile",
        ledger_path=None,  # reproduction check, not test-set tuning
    )

    def show_row(
        label: str, got: dict, tgt_m: float, tgt_err: float, tgt_n: int | None = None
    ):
        dm = got["m"] * 1e3 - tgt_m
        n_str = (
            f"N={got['n_gal']:.0f} (tgt {tgt_n})"
            if tgt_n is not None
            else f"N={got['n_gal']:.0f}"
        )
        print(
            f"  {label:14s}: m={got['m'] * 1e3:+.3f}±{got['m_err'] * 1e3:.3f} "
            f"(tgt {tgt_m:+.3f}±{tgt_err:.3f}, diff={dm:+.3f}) | {n_str}",
            flush=True,
        )

    s_all = score_ref["samples"]["all"]
    show_row(
        "all (tileJK)",
        res_rel_tilejk["overall"],
        s_all["m"][0],
        s_all["m"][1],
        s_all["n"],
    )
    for bname in Z_BIN_NAMES:
        sb = score_ref["samples"][bname]
        show_row(bname, res_rel_tilejk["bins"][bname], sb["m"][0], sb["m"][1], sb["n"])

    iso_tgt = escore_ref["iso_native_mean"]["all"]["estimators"]["release"]
    bl_tgt = escore_ref["blend_native_mean"]["all"]["estimators"]["release"]
    show_row(
        "iso (N_TR=1)",
        res_rel_tilejk["diagnostics"]["isolated"],
        iso_tgt["m"] * 1e3,
        iso_tgt["m_err"] * 1e3,
        escore_ref["iso_native_mean"]["all"]["n_gal"],
    )
    show_row(
        "blend (N_TR>1)",
        res_rel_tilejk["diagnostics"]["blended"],
        bl_tgt["m"] * 1e3,
        bl_tgt["m_err"] * 1e3,
        escore_ref["blend_native_mean"]["all"]["n_gal"],
    )
    lt_tgt = escore_ref["seeing_lt_075_mean"]["all"]["estimators"]["release"]
    ge_tgt = escore_ref["seeing_ge_075_mean"]["all"]["estimators"]["release"]
    show_row(
        "seeing <0.75",
        res_rel_tilejk["diagnostics"]["seeing_lt_075"],
        lt_tgt["m"] * 1e3,
        lt_tgt["m_err"] * 1e3,
        escore_ref["seeing_lt_075_mean"]["all"]["n_gal"],
    )
    show_row(
        "seeing >=0.75",
        res_rel_tilejk["diagnostics"]["seeing_ge_075"],
        ge_tgt["m"] * 1e3,
        ge_tgt["m_err"] * 1e3,
        escore_ref["seeing_ge_075_mean"]["all"]["n_gal"],
    )

    print(
        "\n=== 2. DARK-RC2 STANDARD_CV & ESCORE (FITTED ON TRAIN BLOCKS ONLY) ===",
        flush=True,
    )
    esc_tbl = fit_escore_table("dark_rc2", train_tiles, cache_dir=CACHE_DIR)
    cand_std = make_cell_iv_candidate(esc_tbl, name="cell_iv_trainfit")
    cand_esc = make_escore_candidate(esc_tbl, name="escore_trainfit")

    for eval_split in ("val", "all"):
        r_std = score_candidate(
            cand_std,
            dataset="dark_rc2",
            split=eval_split,
            name=f"cell_iv_{eval_split}",
            jk_unit="block",
            ledger_path=None,
        )
        r_esc = score_candidate(
            cand_esc,
            dataset="dark_rc2",
            split=eval_split,
            name=f"escore_{eval_split}",
            jk_unit="block",
            ledger_path=None,
        )
        cmp = compare_candidates(r_esc, r_std)
        tgt_std = escore_ref["all_native_mean"]["all"]["estimators"]["standard_cv"]
        tgt_esc = escore_ref["all_native_mean"]["all"]["estimators"]["escore_cv_r003"]
        tgt_gain = escore_ref["all_native_mean"]["all"]["sim_gain_cv_vs_std"]
        print(f"  [{eval_split}]:")
        show_row(
            "standard_cv", r_std["overall"], tgt_std["m"] * 1e3, tgt_std["m_err"] * 1e3
        )
        show_row(
            "escore_r003", r_esc["overall"], tgt_esc["m"] * 1e3, tgt_esc["m_err"] * 1e3
        )
        print(
            f"    info_gain(escore/std) = {cmp['overall']['info_gain_ratio']:.4f} "
            f"± {cmp['overall']['info_gain_ratio_err']:.4f} (tgt {tgt_gain:.4f})"
        )

    print(
        "\n=== 3. BALROG COMBINED40 REPRODUCTION (native DES table, tile-JK) ===",
        flush=True,
    )
    des_brg = fit_des_table("balrog_combined40", [], cache_dir=CACHE_DIR)
    cand_brg = make_des_candidate(des_brg, name="balrog_release_native")
    res_brg = score_candidate(
        cand_brg,
        dataset="balrog_combined40",
        name="balrog_release_native",
        jk_unit="tile",
        ledger_path=None,
    )
    brg_s = balrog_ref["combined40"]["balrog"]["0.4"]["samples"]
    show_row(
        "combined40 all",
        res_brg["overall"],
        brg_s["all"]["total"]["m"][0],
        brg_s["all"]["total"]["m"][1],
        brg_s["all"]["n"],
    )
    for bname in Z_BIN_NAMES:
        sb = brg_s[bname]
        show_row(
            f"brg {bname}",
            res_brg["bins"][bname],
            sb["total"]["m"][0],
            sb["total"]["m"][1],
            sb["n"],
        )


if __name__ == "__main__":
    main()
