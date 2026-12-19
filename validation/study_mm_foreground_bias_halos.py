"""Millimeter foreground bias in CMB lensing x galaxies on a real N-body particle-halo lightcone.

Replaces the lognormal shells and Poisson-drawn linear-bias halos of `study_mm_foreground_bias.py`
with a `512^3` particle-mesh N-body lightcone (`fields.nbody.pm_shells`) and real FoF+SO halos
found directly in the evolved particles (`fields.halos.pm_lightcone_halos`). Every halo's tSZ, CIB,
radio emission, and HOD galaxies sit directly on the same collapsed dark-matter peaks that lens
the CMB.

Runs 8 realizations on GPU + CPU, decomposes the bias into `Q(f, f) x g` (including the 150 GHz
CIB-tSZ cross-bispectrum cancellation and the extended-profile residual after point-source
hardening) and `2 Q(T, f) x g` (which vanishes in expectation by `T_u -> -T_u` parity), records
the direct foreground-lensing cross-correlation `r(L)`, and writes
`validation/results/extragalactic_bias_halos.json` and `docs/figures/extragalactic_bias_halos.png`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import cmb, halos, lensing, nbody
from narcissus.fields import extragalactic as eg
from narcissus.galaxies import clustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_mm_foreground_bias as smm  # noqa: E402
from validate_extragalactic import halo_table_by_z, paint_bucketed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
DATA = Path(os.environ.get("DATA", "/scratch/cdaley/narcissus-work/mm-fg-halos"))

COSMO = smm.COSMO
NSIDE = smm.NSIDE  # 1024
LMAX_SH = smm.LMAX_SH  # 2048
LMAX_CMB = smm.LMAX_CMB  # 2500
LMIN_CMB = smm.LMIN_CMB  # 30
LMAX_OUT = smm.LMAX_OUT  # 1500
NU = smm.NU  # 150 GHz
S_CUT = smm.S_CUT  # 5 mJy
CAP_DEG = smm.CAP_DEG  # 30 deg, f_sky = 0.067
NOISE_UK_ARCMIN = smm.NOISE_UK_ARCMIN  # 6.0
FWHM_ARCMIN = smm.FWHM_ARCMIN  # 1.4
Z_MAX = smm.Z_MAX  # 4.0
N_SHELLS = 14
CHUNK = 400_000


def _ensure_spectra_and_tsz_table(data_dir: Path) -> tuple[dict, object]:
    import pickle

    data_dir.mkdir(parents=True, exist_ok=True)
    sp_f = data_dir / "spectra.npz"
    if not sp_f.exists():
        sp = dict(zip(("cl_unl", "cl_len", "cl_kk"), smm.camb_spectra(LMAX_CMB + 500)))
        np.savez(sp_f, **sp)
    else:
        sp = dict(np.load(sp_f))

    tab_f = data_dir / "tsz_table.pkl"
    if not tab_f.exists():
        zg = np.expm1(np.linspace(0.0, math.log1p(Z_MAX + 0.2), 10))
        table = halo_table_by_z(zg, np.geomspace(5e12, 5e15, 14), np.array([1.5, 2.5, 3.5, 4.5, 6.0]))
        tab_f.write_bytes(pickle.dumps(table))
    else:
        table = pickle.loads(tab_f.read_bytes())
    return sp, table


def _paint_foregrounds_from_halos(lc: halos.LightconeHaloCatalog, tsz_table, key: jax.Array, vis: np.ndarray) -> dict[str, np.ndarray]:
    """Paint CIB, radio (< 5 mJy), and tSZ (M_200c > 1e13 Msun) at 150 GHz onto real N-body haloes."""
    fg = {k: np.zeros(12 * NSIDE**2, dtype=np.float64) for k in ("cib", "radio", "tsz")}
    theta = np.radians(90.0 - lc.dec)
    phi = np.radians(lc.ra)
    z = lc.z
    chi = lc.chi
    m200m = lc.m200m
    m200c = lc.m200c

    # CIB & radio in chunks
    for c, lo in enumerate(range(0, lc.size, CHUNK)):
        k_c = jax.random.fold_in(key, c)
        sl = slice(lo, lo + CHUNK)
        src = eg.cib_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], m200m[sl], chi=chi[sl])
        fg["cib"] += paint_bucketed(NSIDE, lambda q: eg.cib_flux(eg.CIB_PARAMS, q, NU), src,
                                    eg.point_pixels(NSIDE, src.theta, src.phi), S_CUT)
        del src
        rs = eg.radio_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], m200m[sl], chi=chi[sl])
        if rs.theta.size:
            fg["radio"] += paint_bucketed(NSIDE, lambda q: eg.radio_flux(eg.RADIO_PARAMS, q, NU), rs,
                                          eg.point_pixels(NSIDE, rs.theta, rs.phi), S_CUT)
        del rs

    # tSZ directly from each halo's actual N-body M_200c > 1e13 Msun
    keep_tsz = m200c > 1e13
    if np.any(keep_tsz):
        tb, pb, zb, mc = theta[keep_tsz], phi[keep_tsz], z[keep_tsz], m200c[keep_tsz]
        conc = np.asarray(bfy.duffy08_concentration(jnp.asarray(mc), jnp.asarray(zb), float(COSMO.h)))
        for lo in range(0, mc.size, 30_000):
            sl = slice(lo, lo + 30_000)
            pairs = bfy.halo_pairs(COSMO, NSIDE, tb[sl], pb[sl], zb[sl], mc[sl], epsilon_max=5.0, min_pixels=0)
            fg["tsz"] += np.asarray(bfy.paint_shell(pairs, tsz_table, jnp.asarray(zb[sl]), jnp.asarray(mc[sl]),
                                                    jnp.asarray(conc[sl]), field="y"))
            del pairs
            jax.clear_caches()

    fg["cib"] = np.asarray(eg.intensity_to_temperature(fg["cib"], NU)) * 1e6
    fg["radio"] = np.asarray(eg.intensity_to_temperature(fg["radio"], NU)) * 1e6
    fg["tsz"] = np.asarray(eg.y_to_temperature(fg["tsz"], NU)) * 1e6
    # Remove in-cap mean (matching study_mm_foreground_bias.py)
    for k in ("cib", "radio", "tsz"):
        fg[k] = (fg[k] - fg[k][vis > 0].mean()) * vis
    return fg


def run_seed(seed: int, args, sp: dict, tsz_table, k_grid: jax.Array, pk_z0: jax.Array,
             chi_edges: np.ndarray, windows: list, w_cmb_born: np.ndarray, cl_tail: np.ndarray,
             vis: np.ndarray, win: np.ndarray, resp, n0, r_mat, n0_bh, bl: np.ndarray,
             nl: np.ndarray, cls_w: dict, cls_t: dict) -> dict:
    t0 = time.perf_counter()
    k_ic, k_tail, k_fg, k_cmb, k_noise, k_gal = jax.random.split(jax.random.key(1000 + seed), 6)

    # 1. N-body PM lightcone shells (512^3 in box_size, painted at nside_paint and degraded to nside=1024)
    lat = jax.random.normal(k_ic, (args.n_part,) * 3, dtype=jnp.float32)
    delta_lin = jax.jit(lambda l: nbody.linear_field(l, args.box_size, k_grid, pk_z0))(lat)
    del lat
    shells_hi = np.asarray(jax.block_until_ready(
        jax.jit(lambda d: nbody.pm_shells(
            COSMO, d, box_size=args.box_size, chi_edges=chi_edges, nside=args.nside_paint,
            a_init=0.08, n_steps_init=6, shells_per_step=1, mesh_factor=2,
            n_blocks=8, margin=64.0, chunk_particles=2**22, neutrinos=False,
        ))(delta_lin)
    ), dtype=np.float32)
    if args.nside_paint != NSIDE:
        deltas = np.stack([hp.ud_grade(s, NSIDE) for s in shells_hi]).astype(np.float32)
    else:
        deltas = shells_hi
    del shells_hi
    t_pm = time.perf_counter() - t0

    # Born CMB convergence from the N-body shells + Gaussian high-z tail beyond Z_MAX
    cpu_dev = jax.devices("cpu")[0]
    kappa_lowz = np.tensordot(w_cmb_born, deltas.astype(np.float64), axes=(0, 0))
    with jax.default_device(cpu_dev):
        kappa_tail = np.asarray(cmb.gaussian_map(jnp.asarray(cl_tail), NSIDE, key=k_tail, lmax=LMAX_SH,
                                                 dtype=jnp.float64, nthreads=args.n_threads))
    kappa = kappa_lowz + kappa_tail

    # 2. Real N-body haloes directly from the evolved particles in the 30 deg polar cap
    t1 = time.perf_counter()
    lc = halos.pm_lightcone_halos(
        COSMO, delta_lin, box_size=args.box_size, chi_edges=chi_edges,
        a_init=0.08, n_steps_init=6, shells_per_step=1, mesh_factor=2,
        min_particles=args.min_particles, sky_cap_deg=CAP_DEG, backend="auto", neutrinos=False,
    )
    del delta_lin
    t_halo = time.perf_counter() - t1

    # 3. Paint CIB, radio, tSZ onto the real N-body haloes
    t2 = time.perf_counter()
    fg = _paint_foregrounds_from_halos(lc, tsz_table, k_fg, vis)
    t_fg = time.perf_counter() - t2

    # 4. Galaxies in the same cap:
    #    (a) Euclid-like n(z), b(z)=1+0.8z on N-body shells (exact apples-to-apples with study_mm_foreground_bias.py)
    #    (b) Real N-body halo-hosted galaxies (direct HOD on lc, z < 2.5)
    zg = np.linspace(0.0, Z_MAX, 400)
    nz = (zg / 0.64) ** 2 * np.exp(-((zg / 0.64) ** 1.5))
    gal = clustering.sample_galaxies(deltas, windows, zg, nz, 1.0, k_gal,
                                     bias=lambda z: 1.0 + 0.8 * z, visibility=vis, nthreads=args.n_threads)
    counts = np.bincount(hp.ang2pix(NSIDE, gal.ra, gal.dec, lonlat=True), minlength=12 * NSIDE**2).astype(np.float64)
    n_gal = gal.ra.size
    del gal

    # Halo-hosted HOD galaxy sample on the same cap (Euclid-like z selection weight)
    hod_cat = clustering.populate_halos_hod(
        lc.ra, lc.dec, lc.z, lc.m200m, COSMO, jax.random.fold_in(k_gal, 1),
        log10_m_min=12.2, sigma_log10_m=0.3, log10_m0=12.2, log10_m1=13.5, alpha_sat=1.0,
        shell=lc.shell, n_shells=N_SHELLS,
    )
    # Keep z < 2.0 to match typical optical lens sample
    sel_z = hod_cat.z < 2.0
    cnt_hod = np.bincount(hp.ang2pix(NSIDE, hod_cat.ra[sel_z], hod_cat.dec[sel_z], lonlat=True),
                          minlength=12 * NSIDE**2).astype(np.float64)
    n_gal_hod = int(sel_z.sum())
    del hod_cat, deltas

    w2 = float(np.mean(win**2))
    g_alm = hp.map2alm(win * (counts / counts[vis > 0].mean() - 1.0) * (vis > 0), lmax=LMAX_OUT, iter=1)
    gh_alm = hp.map2alm(win * (cnt_hod / cnt_hod[vis > 0].mean() - 1.0) * (vis > 0), lmax=LMAX_OUT, iter=1)
    k_alm = hp.map2alm(win * kappa, lmax=LMAX_OUT, iter=1)

    # 5. Lensed CMB, observation, plain & point-source-hardened TT QE (ducc0 SHT runs on CPU)
    t3 = time.perf_counter()
    with jax.default_device(cpu_dev):
        lmax_unl = LMAX_CMB + 300
        alm_unl = cmb.cmb_alm(jnp.asarray(sp["cl_unl"][: lmax_unl + 1]), key=k_cmb, lmax=lmax_unl)
        t_len = cmb.lens_cmb(alm_unl, jnp.asarray(kappa), nside=NSIDE, lmax_cmb=lmax_unl, nthreads=args.n_threads)
        del alm_unl
        noise = cmb.gaussian_map(jnp.asarray(nl), NSIDE, key=k_noise, lmax=LMAX_CMB, dtype=jnp.float64, nthreads=args.n_threads)
        beamed = lambda m: np.asarray(cmb.observe_cmb_maps(jnp.asarray(m), beam_ell=jnp.asarray(bl), lmax=LMAX_CMB,
                                                           nthreads=args.n_threads))
        obs0 = beamed(t_len) + np.asarray(noise)
        del t_len, noise

        def rec_plain(m):
            return np.asarray(cmb.reconstruct_cmb_lensing(
                m, cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                estimator="tt", beam_ell=jnp.asarray(bl), response=resp, nside_out=NSIDE, nthreads=args.n_threads
            ))

        def rec_bh(m):
            return np.asarray(cmb.reconstruct_cmb_lensing_hardened(
                m, cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                beam_ell=jnp.asarray(bl), response_matrix=r_mat, nside_out=NSIDE, nthreads=args.n_threads
            ))

        def cross_both(kmap):
            alm = hp.map2alm(win * kmap, lmax=LMAX_OUT, iter=1)
            return hp.alm2cl(alm, g_alm) / w2, hp.alm2cl(alm, gh_alm) / w2

        fg_tot = fg["cib"] + fg["radio"] + fg["tsz"]
        fg_obs = beamed(fg_tot)

        out = dict(
            seed=seed, n_halo=lc.size, n_halo_tsz=int(np.sum(lc.m200c > 1e13)),
            n_gal=n_gal, n_gal_hod=n_gal_hod, w2=w2,
            cl_kg_true=hp.alm2cl(k_alm, g_alm) / w2,
            cl_kgh_true=hp.alm2cl(k_alm, gh_alm) / w2,
            cl_kk_true=hp.alm2cl(k_alm, k_alm) / w2,
            cl_fg=np.stack([hp.anafast(fg[k] * (vis > 0), lmax=LMAX_CMB) / vis.mean() for k in ("cib", "radio", "tsz")]),
            cl_fg_kappa=np.stack([hp.alm2cl(hp.map2alm(win * fg[k], lmax=LMAX_OUT, iter=1), k_alm) / w2 for k in ("cib", "radio", "tsz")]),
        )

        for tag, kmap in (
            ("none", rec_plain(obs0)),
            ("tsz", rec_plain(obs0 + beamed(fg["tsz"]))),
            ("cib", rec_plain(obs0 + beamed(fg["cib"]))),
            ("radio", rec_plain(obs0 + beamed(fg["radio"]))),
            ("all", rec_plain(obs0 + fg_obs)),
            ("fgfg", rec_plain(fg_obs)),
            ("tsz_fgfg", rec_plain(beamed(fg["tsz"]))),
            ("cib_fgfg", rec_plain(beamed(fg["cib"]))),
            ("bh_none", rec_bh(obs0)),
            ("bh_all", rec_bh(obs0 + fg_obs)),
            ("bh_fgfg", rec_bh(fg_obs)),
            ("bh_tsz", rec_bh(obs0 + beamed(fg["tsz"]))),
            ("bh_cib", rec_bh(obs0 + beamed(fg["cib"]))),
        ):
            c_g, c_gh = cross_both(kmap)
            out[f"cl_kg_{tag}"] = c_g
            out[f"cl_kgh_{tag}"] = c_gh

    t_qe = time.perf_counter() - t3
    np.savez(DATA / f"seed{seed:03d}.npz", **out)
    print(f"seed {seed}: n_halo={lc.size:,} (tSZ={out['n_halo_tsz']:,}), n_gal={n_gal:,}, n_gal_hod={n_gal_hod:,}; "
          f"pm={t_pm:.1f}s, halo={t_halo:.1f}s, fg={t_fg:.1f}s, qe={t_qe:.1f}s", flush=True)
    return out


def summarize_and_plot(data_dir: Path, out_json: Path, out_fig: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(data_dir.glob("seed*.npz"))
    runs = [dict(np.load(f)) for f in files]
    edges = np.array([30, 60, 100, 160, 250, 400, 630, 1000, 1500])
    ell = np.arange(LMAX_OUT + 1)
    lc = np.sqrt(edges[:-1] * edges[1:])
    binned = lambda c: np.array([c[(ell >= a) & (ell < b)].mean() for a, b in zip(edges[:-1], edges[1:])])

    def _agg(prefix: str, true_key: str) -> dict:
        ref = np.mean([binned(r[true_key]) for r in runs], axis=0)
        sel_sum = (ell >= 100) & (ell < 1000)
        ref_sum = float(np.mean([r[true_key][sel_sum].sum() for r in runs]))
        terms = {
            "tsz": lambda r: r[f"{prefix}_tsz"] - r[f"{prefix}_none"],
            "tsz_fgfg": lambda r: r[f"{prefix}_tsz_fgfg"],
            "tsz_2TF": lambda r: r[f"{prefix}_tsz"] - r[f"{prefix}_none"] - r[f"{prefix}_tsz_fgfg"],
            "cib": lambda r: r[f"{prefix}_cib"] - r[f"{prefix}_none"],
            "cib_fgfg": lambda r: r[f"{prefix}_cib_fgfg"],
            "cib_2TF": lambda r: r[f"{prefix}_cib"] - r[f"{prefix}_none"] - r[f"{prefix}_cib_fgfg"],
            "radio": lambda r: r[f"{prefix}_radio"] - r[f"{prefix}_none"],
            "all": lambda r: r[f"{prefix}_all"] - r[f"{prefix}_none"],
            "all_fgfg": lambda r: r[f"{prefix}_fgfg"],
            "cross_fgfg": lambda r: r[f"{prefix}_fgfg"] - r[f"{prefix}_cib_fgfg"] - r[f"{prefix}_tsz_fgfg"],
            "all_2TF": lambda r: r[f"{prefix}_all"] - r[f"{prefix}_none"] - r[f"{prefix}_fgfg"],
            "all_hardened": lambda r: r[f"{prefix}_bh_all"] - r[f"{prefix}_bh_none"],
            "all_hardened_fgfg": lambda r: r[f"{prefix}_bh_fgfg"],
            "all_hardened_2TF": lambda r: r[f"{prefix}_bh_all"] - r[f"{prefix}_bh_none"] - r[f"{prefix}_bh_fgfg"],
            "tsz_hardened": lambda r: r[f"{prefix}_bh_tsz"] - r[f"{prefix}_bh_none"],
            "cib_hardened": lambda r: r[f"{prefix}_bh_cib"] - r[f"{prefix}_bh_none"],
        }
        res = {
            "cl_kg_true_binned": ref.tolist(),
            "recovered_over_true_none": (np.mean([binned(r[f"{prefix}_none"]) for r in runs], 0) / ref).tolist(),
            "recovered_over_true_100_1000": float(np.mean([r[f"{prefix}_none"][sel_sum].sum() for r in runs]) / ref_sum),
        }
        for k, fn in terms.items():
            d = np.array([binned(fn(r)) for r in runs]) / ref
            m = d.mean(0)
            e = d.std(0, ddof=1) / math.sqrt(len(runs)) if len(runs) > 1 else np.zeros(d.shape[1])
            s_vals = np.array([fn(r)[sel_sum].sum() / ref_sum for r in runs])
            res[k] = {
                "frac_mean": m.tolist(),
                "frac_err": e.tolist(),
                "sum_100_1000_mean": float(s_vals.mean()),
                "sum_100_1000_err": float(s_vals.std(ddof=1) / math.sqrt(len(runs))) if len(runs) > 1 else 0.0,
            }
        return res

    # Foregrounds D_ell at ell = 2500 and direct foreground x kappa_true correlation r(L)
    ell_c = np.arange(LMAX_CMB + 1)
    dl_fac = ell_c * (ell_c + 1) / (2.0 * math.pi)
    fg_d2500 = {}
    fg_kappa_r = {}
    for idx, name in enumerate(("cib", "radio", "tsz")):
        cl_m = np.mean([r["cl_fg"][idx] for r in runs], axis=0)
        fg_d2500[name] = float(np.mean((dl_fac * cl_m)[2450:2501]))
        r_arr = np.array([
            binned(r["cl_fg_kappa"][idx]) / np.sqrt(np.maximum(binned(r["cl_fg"][idx][: LMAX_OUT + 1]) * binned(r["cl_kk_true"]), 1e-30))
            for r in runs
        ])
        fg_kappa_r[name] = {
            "mean": r_arr.mean(0).tolist(),
            "err": (r_arr.std(0, ddof=1) / math.sqrt(len(runs)) if len(runs) > 1 else np.zeros(r_arr.shape[1])).tolist(),
        }

    out = {
        "n_seeds": len(runs),
        "L_edges": edges.tolist(),
        "L_centers": lc.tolist(),
        "n_halo_mean": float(np.mean([r["n_halo"] for r in runs])),
        "n_halo_tsz_mean": float(np.mean([r["n_halo_tsz"] for r in runs])),
        "n_gal_mean": float(np.mean([r["n_gal"] for r in runs])),
        "n_gal_hod_mean": float(np.mean([r["n_gal_hod"] for r in runs])),
        "fg_D2500_uK2": fg_d2500,
        "fg_kappa_r": fg_kappa_r,
        "euclid_galaxies": _agg("cl_kg", "cl_kg_true"),
        "hod_galaxies": _agg("cl_kgh", "cl_kgh_true"),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")

    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    eg_res = out["euclid_galaxies"]
    hod_res = out["hod_galaxies"]

    # Panel 1: By component (plain + hardened)
    ax = axes[0]
    for k, col, lab in (
        ("cib", "C1", "CIB"),
        ("tsz", "C0", "tSZ (S19)"),
        ("radio", "C2", "radio ($S<5$ mJy)"),
        ("all", "C3", "all, plain QE"),
        ("all_hardened", "C4", "all, point-source hardened"),
    ):
        ax.errorbar(lc * (1 + 0.015 * len(ax.lines)), eg_res[k]["frac_mean"], eg_res[k]["frac_err"],
                    color=col, marker="o", ms=3.5, capsize=0, label=lab)
    ax.set_title("N-body halos: bias by component")
    ax.set_ylabel(r"$\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$")
    ax.legend(fontsize=7.2, loc="lower left")

    # Panel 2: Decomposition of plain TT QE (Q(f,f), CIB-tSZ cross cancellation, zero-mean 2Q(T,f))
    ax = axes[1]
    for k, col, ls, lab in (
        ("all_fgfg", "C3", "-", r"all $Q(f, f)$"),
        ("cib_fgfg", "C1", "--", r"CIB $Q(f, f)$"),
        ("tsz_fgfg", "C0", "--", r"tSZ $Q(f, f)$"),
        ("cross_fgfg", "C5", "-", r"$2Q(\mathrm{CIB}, \mathrm{tSZ})$ cross"),
        ("all_2TF", "0.45", ":", r"$2Q(T, f)$ (zero-mean parity)"),
    ):
        ax.errorbar(lc * (1 + 0.015 * len(ax.lines)), eg_res[k]["frac_mean"], eg_res[k]["frac_err"],
                    color=col, ls=ls, marker="o", ms=3.3, capsize=0, label=lab)
    ax.set_title(r"Plain TT QE: $Q(f,f)$ cross-cancellation")
    ax.legend(fontsize=7.0, loc="lower left")

    # Panel 3: Euclid g vs real N-body halo HOD g (plain and point-source hardened Q(f,f))
    ax = axes[2]
    for res_d, k, col, ls, mk, lab in (
        (eg_res, "all_fgfg", "C3", "-", "o", r"plain $Q(f,f)$ (Euclid $g$)"),
        (hod_res, "all_fgfg", "C3", "--", "^", r"plain $Q(f,f)$ (halo HOD $g$)"),
        (eg_res, "all_hardened_fgfg", "C4", "-", "o", r"hardened $Q(f,f)$ (Euclid $g$)"),
        (hod_res, "all_hardened_fgfg", "C4", "--", "^", r"hardened $Q(f,f)$ (halo HOD $g$)"),
        (hod_res, "all_2TF", "0.45", ":", "s", r"$2Q(T,f)$ (halo HOD $g$)"),
    ):
        ax.errorbar(lc * (1 + 0.015 * len(ax.lines)), res_d[k]["frac_mean"], res_d[k]["frac_err"],
                    color=col, ls=ls, marker=mk, ms=3.5, capsize=0, label=lab)
    ax.set_title("Extended-profile residual after hardening")
    ax.legend(fontsize=7.0, loc="lower left")

    for a in axes:
        a.axhline(0.0, color="k", lw=0.6)
        a.set(xscale="log", xlabel="$L$")
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_json} and {out_fig}", flush=True)
    for gname in ("euclid_galaxies", "hod_galaxies"):
        print(f"=== {gname} (summed 100 <= L < 1000) ===", flush=True)
        for k in ("cib", "cib_fgfg", "cib_2TF", "tsz", "tsz_fgfg", "tsz_2TF", "radio",
                  "all", "all_fgfg", "cross_fgfg", "all_2TF", "all_hardened", "all_hardened_fgfg", "all_hardened_2TF"):
            v = out[gname][k]
            print(f"  {k:20s}: {100*v['sum_100_1000_mean']:+6.2f} +/- {100*v['sum_100_1000_err']:.2f}%", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--n-part", type=int, default=512)
    p.add_argument("--box-size", type=float, default=700.0)
    p.add_argument("--nside-paint", type=int, default=2048)
    p.add_argument("--min-particles", type=int, default=12)
    p.add_argument("--n-threads", type=int, default=16)
    p.add_argument("--out-json", type=Path, default=RESULTS / "extragalactic_bias_halos.json")
    p.add_argument("--out-fig", type=Path, default=FIGURES / "extragalactic_bias_halos.png")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    if args.plot_only:
        summarize_and_plot(DATA, args.out_json, args.out_fig)
        return

    sp, tsz_table = _ensure_spectra_and_tsz_table(DATA)
    bg = nbody.background(COSMO)
    chi_max = float(bg.at(bg.chi, jnp.asarray(1.0 / (1.0 + Z_MAX))))
    chi_edges = np.linspace(0.0, chi_max, N_SHELLS + 1)
    windows = nbody.shell_windows(COSMO, chi_edges)

    # Born weights for CMB source at z = 1090
    d_h = theory.C_KMS / 100.0 / float(COSMO.h)
    chi_cmb = float(lensing.flat_lcdm_background(jnp.asarray(1090.0), float(COSMO.omega_m))[0])
    centres = 0.5 * (chi_edges[1:] + chi_edges[:-1])
    a_c = np.asarray(bg.a_of_chi(jnp.asarray(centres)))
    z_c = 1.0 / a_c - 1.0
    e_c = np.asarray(bg.at(bg.e, jnp.asarray(a_c)))
    w_cmb_born = np.asarray(lensing.born_weights(
        jnp.asarray([chi_cmb]), jnp.asarray(z_c), jnp.ones_like(z_c),
        jnp.asarray(centres / d_h), jnp.asarray(e_c), float(COSMO.omega_m),
        chi_edges=jnp.asarray(chi_edges / d_h),
    ))[0]

    # High-z tail spectrum beyond z = 4 (cl_kk_full - cl_kk_lowz), cached
    cls_f = DATA / "shell_cls_th.npy"
    if cls_f.exists():
        shell_cls_th = np.load(cls_f)
    else:
        shell_cls_th = np.asarray(theory.shell_cls(COSMO, windows, lmax=LMAX_SH))
        np.save(cls_f, shell_cls_th)
    cl_kk_lowz = np.einsum("i,j,ijl->l", w_cmb_born, w_cmb_born, shell_cls_th)
    cl_tail = np.maximum(sp["cl_kk"][: LMAX_SH + 1] - cl_kk_lowz, 0.0)
    cl_tail[:2] = 0.0

    # Precompute QE responses once (on CPU for ducc0)
    ell = np.arange(LMAX_CMB + 1)
    sig = math.radians(FWHM_ARCMIN / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ell * (ell + 1) * sig**2)
    nl = np.full(LMAX_CMB + 1, math.radians(NOISE_UK_ARCMIN / 60.0) ** 2)
    cls_w = {"tt": sp["cl_len"][: LMAX_CMB + 1]}
    cls_t = {"tt": sp["cl_len"][: LMAX_CMB + 1] + nl / bl**2}
    with jax.default_device(jax.devices("cpu")[0]):
        resp, n0 = cmb.qe_response_n0(cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                                      estimator="tt", nthreads=args.n_threads)
        r_mat, _, n0_bh = cmb.qe_hardened_response_n0(cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB,
                                                      lmax_out=LMAX_OUT, nthreads=args.n_threads)
    vis = smm.cap_map(NSIDE, CAP_DEG)
    win = smm.apodized_cap(NSIDE, CAP_DEG)

    k_grid = jnp.geomspace(1e-4, 20.0, 2048)
    pk_z0 = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))

    for s in range(args.start_seed, args.start_seed + args.n_seeds):
        run_seed(s, args, sp, tsz_table, k_grid, pk_z0, chi_edges, windows, w_cmb_born, cl_tail,
                 vis, win, resp, n0, r_mat, n0_bh, bl, nl, cls_w, cls_t)

    summarize_and_plot(DATA, args.out_json, args.out_fig)


if __name__ == "__main__":
    main()
