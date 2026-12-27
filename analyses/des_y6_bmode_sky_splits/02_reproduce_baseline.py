"""Reproduce whole-catalogue DES Y6 B-modes at ell = 1000-2048 using:
  1. Catalogue-based pseudo-Cl (ducc0 + NaMaster, zero pixel-window bias)
  2. Map-based NaMaster at nside=1024 (with and without pixwin deconvolution)
  3. 20-region sky jackknife (patch_num // 10, exact leave-one-out alm subtraction)
  4. 20 random rotations of the exact same galaxies (noise bias & variance)

Memory-safe: streams parquet files in 5M-row batches and releases pyarrow pool (~1.5 GB peak RAM).
"""
import gc
import json
import os
import time

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pymaster as nmt

from cat_pcl import CatalogAccumulator, make_linear_bins

DES_DIR = os.path.expanduser(
    "~/nibi_mirror/project/6001537/cmurray/epona_holiday_kit_dec2026/04_desy6_and_hydrosims"
)
RESP_JSON = os.path.join(DES_DIR, "des_y6_response.json")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT_DIR, exist_ok=True)

LMAX = 2048
N_JK = 20
N_ROT = 20
NSIDE_MAP = 1024
BATCH_ROWS = 5_000_000


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def make_wide_bin(lmax=LMAX):
    """Two-band binning: [2, 1000) and [1000, 2049) for single-bandpower ell=1000-2048."""
    ells = np.arange(2, lmax + 1, dtype=int)
    bpws = (ells >= 1000).astype(int)
    return nmt.NmtBin(ells=ells, bpws=bpws, lmax=lmax)


def bin_mean_e(pq_path):
    """Compute exact weighted mean (e1, e2) streaming in batches."""
    sw = 0.0
    se1 = 0.0
    se2 = 0.0
    n = 0
    pf = pq.ParquetFile(pq_path)
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["w", "gauss_g_1", "gauss_g_2"]):
        w = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float64)
        e1 = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float64)
        e2 = batch.column(2).to_numpy(zero_copy_only=False).astype(np.float64)
        sw += float(w.sum())
        se1 += float(np.sum(w * e1))
        se2 += float(np.sum(w * e2))
        n += w.size
    pa.default_memory_pool().release_unused()
    return n, se1 / sw, se2 / sw


def main():
    t0 = time.time()
    resp = json.load(open(RESP_JSON))
    bn_lin = make_linear_bins(lmax=LMAX, ell_min=2, dell=100)
    bn_wide = make_wide_bin(lmax=LMAX)
    ell_lin = bn_lin.get_effective_ells()
    ell_wide = bn_wide.get_effective_ells()
    log(f"Linear bins ({len(ell_lin)}): {ell_lin[0]:.1f}..{ell_lin[-1]:.1f}; wide: {ell_wide}")

    mean_e = {}
    for b in range(4):
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        n_b, m1, m2 = bin_mean_e(pq_path)
        mean_e[b] = (m1, m2)
        log(f"bin {b}: n={n_b}, R={resp['bins'][str(b)]['R']:.5f}, mean_e=({m1:+.2e},{m2:+.2e})")

    nalm = hp.Alm.getsize(LMAX)
    acc_full = CatalogAccumulator(lmax=LMAX, nthreads=2)
    jk_alm_path = os.path.join(OUT_DIR, "_tmp_base_jk_alm.dat")
    jk_malm_path = os.path.join(OUT_DIR, "_tmp_base_jk_malm.dat")
    jk_alm = np.memmap(jk_alm_path, dtype=np.complex64, mode="w+", shape=(N_JK, 2, nalm))
    jk_malm = np.memmap(jk_malm_path, dtype=np.complex64, mode="w+", shape=(N_JK, nalm))
    jk_alm[:] = 0
    jk_malm[:] = 0
    jk_Nw = np.zeros(N_JK, dtype=np.float64)
    jk_Nf = np.zeros(N_JK, dtype=np.float64)

    npix = hp.nside2npix(NSIDE_MAP)
    W_map = np.zeros(npix, dtype=np.float64)
    G1_map = np.zeros(npix, dtype=np.float64)
    G2_map = np.zeros(npix, dtype=np.float64)
    W2E2_map = np.zeros(npix, dtype=np.float64)

    # Pass 1: streaming data + 20 JK regions + map1024 sums (~1.6 GB peak RAM)
    for b in range(4):
        tb = time.time()
        R_b = float(resp["bins"][str(b)]["R"])
        m1, m2 = mean_e[b]
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        pf = pq.ParquetFile(pq_path)
        cols = ["ra", "dec", "w", "gauss_g_1", "gauss_g_2", "patch_num"]
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=cols):
            ra = batch.column(0).to_numpy(zero_copy_only=False)
            dec = batch.column(1).to_numpy(zero_copy_only=False)
            w = batch.column(2).to_numpy(zero_copy_only=False)
            g1 = ((batch.column(3).to_numpy(zero_copy_only=False) - m1) / R_b).astype(np.float32)
            g2 = ((batch.column(4).to_numpy(zero_copy_only=False) - m2) / R_b).astype(np.float32)
            jk = (batch.column(5).to_numpy(zero_copy_only=False) // 10).astype(np.int16)

            for k in range(N_JK):
                sel = jk == k
                if not np.any(sel):
                    continue
                acc_k = CatalogAccumulator(lmax=LMAX, nthreads=2)
                acc_k.add_chunk(ra[sel], dec[sel], w[sel], g1[sel], g2[sel], sub_chunk=BATCH_ROWS)
                acc_full.add_accumulator(acc_k, sign=1.0)
                jk_alm[k] += acc_k.alm.astype(np.complex64)
                jk_malm[k] += acc_k.alm_mask.astype(np.complex64)
                jk_Nw[k] += acc_k.Nw
                jk_Nf[k] += acc_k.Nf
                del acc_k

            pix = hp.ang2pix(NSIDE_MAP, ra.astype(np.float64), dec.astype(np.float64), lonlat=True)
            W_map += np.bincount(pix, weights=w, minlength=npix)
            G1_map += np.bincount(pix, weights=w * g1, minlength=npix)
            G2_map += np.bincount(pix, weights=w * g2, minlength=npix)
            W2E2_map += np.bincount(pix, weights=0.5 * (w * w) * (g1 * g1 + g2 * g2), minlength=npix)
            del ra, dec, w, g1, g2, jk, pix
        pa.default_memory_pool().release_unused()
        gc.collect()
        log(f"Pass 1 bin {b} done in {time.time() - tb:.1f}s")

    log("Building catalogue workspaces (linear + wide)...")
    wsp_lin = acc_full.build_workspace(bn_lin)
    wsp_wide = acc_full.build_workspace(bn_wide)
    cl_cat_lin = acc_full.decouple(wsp_lin)
    cl_cat_wide = acc_full.decouple(wsp_wide)

    log("Computing 20 leave-one-out sky jackknife spectra...")
    jk_bb_lin = np.zeros((N_JK, ell_lin.size))
    jk_ee_lin = np.zeros((N_JK, ell_lin.size))
    jk_bb_wide = np.zeros((N_JK, ell_wide.size))
    for k in range(N_JK):
        acc_loo = CatalogAccumulator(lmax=LMAX, nthreads=2)
        acc_loo.alm = acc_full.alm - jk_alm[k].astype(np.complex128)
        acc_loo.alm_mask = acc_full.alm_mask - jk_malm[k].astype(np.complex128)
        acc_loo.Nw = acc_full.Nw - jk_Nw[k]
        acc_loo.Nf = acc_full.Nf - jk_Nf[k]
        pcl_k = acc_loo.coupled_cl()
        wsp_k = acc_loo.build_workspace(bn_lin)
        cl_k_lin = wsp_k.decouple_cell(pcl_k)
        wsp_k.update_bins(bn_wide)
        cl_k_wide = wsp_k.decouple_cell(pcl_k)
        jk_ee_lin[k] = cl_k_lin[0]
        jk_bb_lin[k] = cl_k_lin[3]
        jk_bb_wide[k] = cl_k_wide[3]
        del wsp_k, acc_loo, pcl_k
        gc.collect()
    del jk_alm, jk_malm, jk_Nw, jk_Nf
    for p in (jk_alm_path, jk_malm_path):
        if os.path.exists(p):
            os.remove(p)
    gc.collect()

    # Pass 2: 20 random rotations (streaming in 5M-row batches, memmap rot_alm -> ~0.9 GB peak RAM)
    log(f"Pass 2: running {N_ROT} random rotations (catalogue estimator)...")
    rot_alm_path = os.path.join(OUT_DIR, "_tmp_base_rot_alm.dat")
    rot_alm = np.memmap(rot_alm_path, dtype=np.complex64, mode="w+", shape=(N_ROT, 2, nalm))
    rot_alm[:] = 0
    rot_Nf = np.zeros(N_ROT, dtype=np.float64)
    for b in range(4):
        tr = time.time()
        R_b = float(resp["bins"][str(b)]["R"])
        m1, m2 = mean_e[b]
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        pf = pq.ParquetFile(pq_path)
        cols = ["ra", "dec", "w", "gauss_g_1", "gauss_g_2"]
        for bi, batch in enumerate(pf.iter_batches(batch_size=BATCH_ROWS, columns=cols)):
            ra = batch.column(0).to_numpy(zero_copy_only=False)
            dec = batch.column(1).to_numpy(zero_copy_only=False)
            w = batch.column(2).to_numpy(zero_copy_only=False)
            g1 = ((batch.column(3).to_numpy(zero_copy_only=False) - m1) / R_b).astype(np.float32)
            g2 = ((batch.column(4).to_numpy(zero_copy_only=False) - m2) / R_b).astype(np.float32)
            for r in range(N_ROT):
                rng = np.random.default_rng(100000 + r * 1000 + b * 100 + bi)
                phi = rng.uniform(0.0, 2.0 * np.pi, g1.size).astype(np.float32)
                cphi = np.cos(phi)
                sphi = np.sin(phi)
                del phi
                r1 = g1 * cphi - g2 * sphi
                r2 = g1 * sphi + g2 * cphi
                del cphi, sphi
                acc_r = CatalogAccumulator(lmax=LMAX, nthreads=2)
                acc_r.add_chunk(ra, dec, w, r1, r2, sub_chunk=BATCH_ROWS, compute_mask=False)
                rot_alm[r] += acc_r.alm.astype(np.complex64)
                rot_Nf[r] += acc_r.Nf
                del acc_r, r1, r2
            del ra, dec, w, g1, g2
        pa.default_memory_pool().release_unused()
        gc.collect()
        log(f"Pass 2 bin {b}: {N_ROT} rotations done in {time.time() - tr:.1f}s")

    rot_bb_lin = np.zeros((N_ROT, ell_lin.size))
    rot_ee_lin = np.zeros((N_ROT, ell_lin.size))
    rot_bb_wide = np.zeros((N_ROT, ell_wide.size))
    for r in range(N_ROT):
        a0 = rot_alm[r, 0].astype(np.complex128)
        a1 = rot_alm[r, 1].astype(np.complex128)
        pcl = np.array([
            hp.alm2cl(a0, lmax=LMAX) - rot_Nf[r],
            hp.alm2cl(a0, a1, lmax=LMAX),
            hp.alm2cl(a0, a1, lmax=LMAX),
            hp.alm2cl(a1, lmax=LMAX) - rot_Nf[r],
        ])
        cl_r_lin = wsp_lin.decouple_cell(pcl)
        cl_r_wide = wsp_wide.decouple_cell(pcl)
        rot_ee_lin[r] = cl_r_lin[0]
        rot_bb_lin[r] = cl_r_lin[3]
        rot_bb_wide[r] = cl_r_wide[3]
    del rot_alm, rot_Nf, wsp_lin, wsp_wide
    if os.path.exists(rot_alm_path):
        os.remove(rot_alm_path)
    gc.collect()

    jk_scale = (N_JK - 1.0) / N_JK
    d_lin = jk_bb_lin - jk_bb_lin.mean(axis=0, keepdims=True)
    cov_jk_lin = jk_scale * (d_lin.T @ d_lin)
    sig_jk_lin = np.sqrt(np.diag(cov_jk_lin))
    sig_jk_wide = float(np.sqrt(jk_scale * np.sum((jk_bb_wide[:, 1] - jk_bb_wide[:, 1].mean()) ** 2)))
    sig_rot_lin = np.std(rot_bb_lin, axis=0, ddof=1)
    sig_rot_wide = float(np.std(rot_bb_wide[:, 1], ddof=1))

    # Map-based nside=1024 comparison (weight-masked, with & without pixwin)
    log("Computing nside=1024 map-based comparison (with & without pixwin)...")
    ok = W_map > 0
    Q_map = np.zeros(npix, dtype=np.float64)
    U_map = np.zeros(npix, dtype=np.float64)
    Q_map[ok] = -G1_map[ok] / W_map[ok]
    U_map[ok] = G2_map[ok] / W_map[ok]
    pw1024 = hp.pixwin(NSIDE_MAP, pol=True)[1][: LMAX + 1]

    map_results = {}
    for label, beam in [("map1024_nopw", None), ("map1024_pw", pw1024)]:
        f_m = nmt.NmtField(W_map, [Q_map, U_map], beam=beam, lmax=LMAX, n_iter=0)
        w_m_lin = nmt.NmtWorkspace.from_fields(f_m, f_m, bn_lin)
        w_m_wide = nmt.NmtWorkspace.from_fields(f_m, f_m, bn_wide)
        pcl_m = nmt.compute_coupled_cell(f_m, f_m)
        cl_m_lin = w_m_lin.decouple_cell(pcl_m)
        cl_m_wide = w_m_wide.decouple_cell(pcl_m)
        omega_pix = 4.0 * np.pi / npix
        nl_coupled = omega_pix * float(np.sum(W2E2_map)) / npix
        pcl_noise = np.zeros_like(pcl_m)
        pcl_noise[0] = nl_coupled
        pcl_noise[3] = nl_coupled
        cl_n_lin = w_m_lin.decouple_cell(pcl_noise)
        cl_n_wide = w_m_wide.decouple_cell(pcl_noise)
        map_results[label] = {
            "ee_lin": cl_m_lin[0] - cl_n_lin[0],
            "bb_lin": cl_m_lin[3] - cl_n_lin[3],
            "bb_wide": cl_m_wide[3] - cl_n_wide[3],
        }

    m_hi = ell_lin >= 1000.0
    w_iv = 1.0 / (sig_rot_lin[m_hi] ** 2)
    bb_lin_mean = float(np.sum(w_iv * cl_cat_lin[3, m_hi]) / np.sum(w_iv))
    bb_lin_err_rot = float(np.sqrt(1.0 / np.sum(w_iv)))
    jk_means = np.sum(w_iv[None, :] * jk_bb_lin[:, m_hi], axis=1) / np.sum(w_iv)
    bb_lin_err_jk = float(np.sqrt(jk_scale * np.sum((jk_means - jk_means.mean()) ** 2)))

    ee_cat_hi = float(np.mean(cl_cat_lin[0, m_hi]))
    ee_nopw_hi = float(np.mean(map_results["map1024_nopw"]["ee_lin"][m_hi]))
    ee_pw_hi = float(np.mean(map_results["map1024_pw"]["ee_lin"][m_hi]))
    pw_bias_ee = (ee_nopw_hi / ee_cat_hi) - 1.0
    pw_corr_ee = (ee_pw_hi / ee_cat_hi) - 1.0

    summary = {
        "n_gal_total": int(acc_full.n_gal),
        "cat_wide_1000_2048": {
            "bb": float(cl_cat_wide[3, 1]),
            "ee": float(cl_cat_wide[0, 1]),
            "rot_mean": float(rot_bb_wide[:, 1].mean()),
            "sig_rot": sig_rot_wide,
            "sig_jk": sig_jk_wide,
            "snr_rot": float(cl_cat_wide[3, 1] / sig_rot_wide),
            "snr_jk": float(cl_cat_wide[3, 1] / sig_jk_wide),
        },
        "cat_lin_1000_2002": {
            "bb_ivw_mean": bb_lin_mean,
            "sig_rot": bb_lin_err_rot,
            "sig_jk": bb_lin_err_jk,
            "snr_rot": float(bb_lin_mean / bb_lin_err_rot),
            "snr_jk": float(bb_lin_mean / bb_lin_err_jk),
        },
        "map1024_comparison": {
            "nopw_bb_wide": float(map_results["map1024_nopw"]["bb_wide"][1]),
            "pw_bb_wide": float(map_results["map1024_pw"]["bb_wide"][1]),
            "nopw_vs_cat_bb_ratio": float(map_results["map1024_nopw"]["bb_wide"][1] / cl_cat_wide[3, 1]),
            "pw_vs_cat_bb_ratio": float(map_results["map1024_pw"]["bb_wide"][1] / cl_cat_wide[3, 1]),
            "ee_hi_cat": ee_cat_hi,
            "ee_hi_nopw": ee_nopw_hi,
            "ee_hi_pw": ee_pw_hi,
            "pw_bias_ee_pct": float(100.0 * pw_bias_ee),
            "pw_corr_ee_pct": float(100.0 * pw_corr_ee),
        },
        "elapsed_s": float(time.time() - t0),
    }

    np.savez(
        os.path.join(OUT_DIR, "baseline_desy6.npz"),
        ell_lin=ell_lin,
        ell_wide=ell_wide,
        cl_cat_lin=cl_cat_lin,
        cl_cat_wide=cl_cat_wide,
        rot_bb_lin=rot_bb_lin,
        rot_ee_lin=rot_ee_lin,
        rot_bb_wide=rot_bb_wide,
        jk_bb_lin=jk_bb_lin,
        jk_ee_lin=jk_ee_lin,
        jk_bb_wide=jk_bb_wide,
        cov_jk_lin=cov_jk_lin,
        sig_jk_lin=sig_jk_lin,
        sig_rot_lin=sig_rot_lin,
        map1024_nopw_ee_lin=map_results["map1024_nopw"]["ee_lin"],
        map1024_nopw_bb_lin=map_results["map1024_nopw"]["bb_lin"],
        map1024_pw_ee_lin=map_results["map1024_pw"]["ee_lin"],
        map1024_pw_bb_lin=map_results["map1024_pw"]["bb_lin"],
    )
    with open(os.path.join(OUT_DIR, "baseline_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
