"""Quantify E->B mode-coupling / lmax=2048 truncation leakage on every sky-split mask.

Runs a noiseless pure-E Gaussian sky (using DES Y6 theory C_ell^EE from stage1_cat.npz,
with true B=0) sampled onto each split's High and Low weight masks at nside=1024 (with
pixwin=1, i.e. exact pure-E on the mask) and decoupled at lmax=2048 with the exact same
linear binning [1002, 2002). Checks both absolute leakage in each half and differential
leakage (High - Low).
"""
import importlib
import json
import os
import time

import healpy as hp
import numpy as np
import pymaster as nmt

from cat_pcl import make_linear_bins

SP_DIR = os.path.expanduser("~/data/public/des/y6-sp-maps")
STAGE1 = os.path.expanduser(
    "~/nibi_mirror/scratch/cmurray/des_y6_bmode_reconcile/out_ablation_fast/stage1_cat.npz"
)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
LMAX = 2048
NSIDE = 1024
NPIX = hp.nside2npix(NSIDE)
N_MOCK = 5


def main():
    t0 = time.time()
    m3 = importlib.import_module("03_sky_splits")
    z_nep = np.load(os.path.join(SP_DIR, "y6_nepoch_i_1024_RING.npz"))
    W_full = np.zeros(NPIX, dtype=np.float64)
    W_full[z_nep["pix"]] = z_nep["w"]

    s1 = np.load(STAGE1)
    cl_ee = s1["cl_theory_ee"]  # up to 3071
    lmax_sim = min(len(cl_ee) - 1, 3 * NSIDE - 1)

    # Generate N_MOCK pure-E skies at nside=1024 (lmax_sim=3071)
    q_skies = []
    u_skies = []
    for i in range(N_MOCK):
        np.random.seed(9000 + i)
        alm_e = hp.synalm(cl_ee[: lmax_sim + 1], lmax=lmax_sim, new=True)
        q, u = hp.alm2map_spin([alm_e, np.zeros_like(alm_e)], NSIDE, 2, lmax_sim)
        q_skies.append(q)
        u_skies.append(u)

    bn = make_linear_bins(lmax=LMAX, ell_min=2, dell=100)
    ell = bn.get_effective_ells()
    m_hi = ell >= 1000.0
    wm = 2.0 * ell[m_hi] + 1.0
    wm /= wm.sum()

    results = {}
    for sp in ("full",) + m3.VALID_SPLITS:
        if sp == "full":
            masks = {"full": W_full}
        else:
            sp_map, q_hi = m3.load_split_map(sp)
            pix_cls, _ = m3.compute_threshold_and_masks(sp_map, q_hi)
            masks = {
                "high": np.where(pix_cls == 1, W_full, 0.0),
                "low": np.where(pix_cls == 0, W_full, 0.0),
            }
        res_sp = {}
        for label, mask in masks.items():
            f0 = nmt.NmtField(mask, [q_skies[0], u_skies[0]], lmax=LMAX, n_iter=0)
            wsp = nmt.NmtWorkspace.from_fields(f0, f0, bn)
            bbs = []
            ees = []
            for i in range(N_MOCK):
                fi = nmt.NmtField(mask, [q_skies[i], u_skies[i]], lmax=LMAX, n_iter=0)
                cl = wsp.decouple_cell(nmt.compute_coupled_cell(fi, fi))
                ees.append(float(cl[0, m_hi] @ wm))
                bbs.append(float(cl[3, m_hi] @ wm))
            res_sp[label] = {
                "bb_mean": float(np.mean(bbs)),
                "bb_std": float(np.std(bbs, ddof=1)),
                "ee_mean": float(np.mean(ees)),
            }
        if sp != "full":
            res_sp["diff_bb"] = res_sp["high"]["bb_mean"] - res_sp["low"]["bb_mean"]
        results[sp] = res_sp
        if sp == "full":
            print(f"full              : pure-E BB_leak = {res_sp['full']['bb_mean']*1e11:+.4f} +/- {res_sp['full']['bb_std']*1e11:.4f} x1e-11", flush=True)
        else:
            print(
                f"{sp:18s}: hi={res_sp['high']['bb_mean']*1e11:+.4f}, lo={res_sp['low']['bb_mean']*1e11:+.4f}, "
                f"diff={res_sp['diff_bb']*1e11:+.4f} x1e-11",
                flush=True,
            )

    out_path = os.path.join(OUT_DIR, "pure_e_leakage.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
