"""Survey-scale millimeter foreground bias on CMB lensing x galaxies at `nside = 2048`, `lmax_cmb = 3000`.

Upgrades `study_mm_foreground_bias.py` to survey-realistic resolution and calibrated tSZ:
- `nside = 2048`, `lmax_cmb = 3000`, `lmax_out = 2000`, 1.4 arcmin beam, 6 uK-arcmin white noise;
- Calibrated Battaglia et al. (2012) AGN tSZ via `baryonify.halo_table(..., model="battaglia")`,
  alongside Shang et al. (2012) CIB and Sehgal et al. (2010) radio sources (`S_150 < 5 mJy`);
- Evaluates five temperature-only quadratic estimators on identical CMB, noise, and galaxies:
  1. Plain TT (`reconstruct_cmb_lensing`)
  2. Point-source hardened (`reconstruct_cmb_lensing_hardened`, `profile_ell=None`)
  3. Profile hardened (`reconstruct_cmb_lensing_hardened`, `profile_ell ~ sqrt(C_ell^tSZ)`)
  4. Ideal tSZ-free cleaned gradient (`reconstruct_cmb_lensing`, `grad_map` without tSZ)
  5. 217 GHz tSZ-nulled cleaned gradient (`reconstruct_cmb_lensing`, `grad_map` at 217 GHz
     carrying CIB_217 + radio_217 with zero tSZ).

Writes `validation/results/mm_foreground_bias_2048.json` and `docs/figures/mm_foreground_bias_2048.png`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import cmb, lensing, lognormal
from narcissus.fields import extragalactic as eg
from narcissus.galaxies import clustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_mm_foreground_bias import apodized_cap, camb_spectra, cap_map, tinker_tables  # noqa: E402
from validate_extragalactic import m200m_to_m200c, paint_bucketed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"
OUT_JSON = ROOT / "validation" / "results" / "mm_foreground_bias_2048.json"
FIG_OUT = ROOT / "docs" / "figures" / "mm_foreground_bias_2048.png"

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
NSIDE = 2048
LMAX_SH = 3072
LMAX_CMB = 3000
LMIN_CMB = 30
LMAX_OUT = 2000
NU_150 = 150.0
NU_217 = 217.0
S_CUT = 5e-3  # Jy at 150 GHz
CAP_DEG = 25.0  # f_sky = 0.0468
NOISE_UK_ARCMIN = 6.0
NOISE_217_UK_ARCMIN = 12.0  # realistic higher 217 GHz noise (SO/SPT-3G-like)
FWHM_ARCMIN = 1.4
LOG10_M = np.arange(12.05, 15.6, 0.1)
Z_MAX = 4.0
N_SHELLS = 12  # 11 shells
CHUNK = 400_000


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _paint_foregrounds_seed(
    seed: int,
    deltas: np.ndarray,
    shells: list,
    vis: np.ndarray,
    z_halo: np.ndarray,
    dens: np.ndarray,
    bias: np.ndarray,
    bat_table: bfy.HaloTable,
    z_tab: np.ndarray,
    chi_tab: np.ndarray,
    nthreads: int,
) -> tuple[dict[str, np.ndarray], int]:
    """Draw halos shell-by-shell in the cap and paint 150 GHz (tSZ, CIB, radio) and 217 GHz (CIB, radio)."""
    npix = 12 * NSIDE**2
    fg = {k: np.zeros(npix, dtype=np.float64) for k in ("tsz_150", "cib_150", "radio_150", "cib_217", "radio_217")}
    hod = dict(log10_m_min=-10.0, sigma_log10_m=1.0, log10_m0=30.0, log10_m1=31.0, alpha_sat=1.0)
    k_base = jax.random.fold_in(jax.random.key(seed), 1)
    paint_y_jit = jax.jit(lambda pr, tb, z, M, c: bfy.paint_shell(pr, tb, z, M, c, field="y"))
    n_halo_tot = 0

    for s, sh in enumerate(shells):
        t0 = time.perf_counter()
        k_s = jax.random.fold_in(k_base, s)
        rng = np.random.default_rng(int(jax.random.randint(k_s, (), 0, 2**31 - 1)))
        cat = clustering.sample_halo_galaxies(
            deltas[s : s + 1], [sh], COSMO, z_halo, LOG10_M, dens, bias, k_s,
            visibility=vis, nthreads=nthreads, **hod,
        )
        theta = np.radians(90.0 - cat.dec)
        phi = np.radians(cat.ra)
        z = cat.z
        M = cat.halo_mass * 10.0 ** rng.uniform(-0.05, 0.05, cat.ra.size)
        del cat
        n_halo_tot += int(M.size)

        # CIB and radio at 150 GHz and 217 GHz (masking S_150 > S_CUT)
        for c_idx, lo in enumerate(range(0, M.size, CHUNK)):
            k_c = jax.random.fold_in(k_s, c_idx)
            sl = slice(lo, lo + CHUNK)
            chi = np.interp(z[sl], z_tab, chi_tab)

            src = eg.cib_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
            pix = eg.point_pixels(NSIDE, src.theta, src.phi)
            f150 = np.asarray(eg.cib_flux(eg.CIB_PARAMS, src, NU_150))
            keep_c = f150 < S_CUT
            if np.any(keep_c):
                fg["cib_150"] += np.bincount(pix[keep_c], weights=f150[keep_c], minlength=npix)
                f217 = np.asarray(eg.cib_flux(eg.CIB_PARAMS, src, NU_217))
                fg["cib_217"] += np.bincount(pix[keep_c], weights=f217[keep_c], minlength=npix)
            del src, pix, f150

            rs = eg.radio_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
            if rs.theta.size:
                pix_r = eg.point_pixels(NSIDE, rs.theta, rs.phi)
                r150 = np.asarray(eg.radio_flux(eg.RADIO_PARAMS, rs, NU_150))
                keep_r = r150 < S_CUT
                if np.any(keep_r):
                    fg["radio_150"] += np.bincount(pix_r[keep_r], weights=r150[keep_r], minlength=npix)
                    r217 = np.asarray(eg.radio_flux(eg.RADIO_PARAMS, rs, NU_217))
                    fg["radio_217"] += np.bincount(pix_r[keep_r], weights=r217[keep_r], minlength=npix)
                del pix_r, r150
            del rs

        # Calibrated Battaglia 2012 tSZ for M_200c > 1e13 Msun
        big = M > 8e12
        if np.any(big):
            Mc = m200m_to_m200c(M[big], z[big])
            keep = Mc > 1e13
            if np.any(keep):
                tb, pb, zb, Mc = theta[big][keep], phi[big][keep], z[big][keep], Mc[keep]
                cc = np.full(Mc.size, 4.0, dtype=np.float64)
                pairs = bfy.halo_pairs(COSMO, NSIDE, tb, pb, zb, Mc, epsilon_max=5.0, min_pixels=0, chunk=1 << 21)
                y_s = np.asarray(paint_y_jit(pairs, bat_table, jnp.asarray(zb), jnp.asarray(Mc), jnp.asarray(cc)))
                fg["tsz_150"] += y_s
                del pairs, y_s
                jax.clear_caches()

        print(f"    shell {s:2d}/{len(shells)}: {M.size:,} halos ({time.perf_counter()-t0:.1f}s, RSS={_peak_rss_gib():.1f} GiB)", flush=True)
        gc.collect()

    # Convert flux/pixel to Jy/sr then uK (and y to uK)
    omega_pix = 4.0 * math.pi / npix
    for nu, suffix in ((NU_150, "150"), (NU_217, "217")):
        for comp in ("cib", "radio"):
            k = f"{comp}_{suffix}"
            fg[k] = np.asarray(eg.intensity_to_temperature(fg[k] / omega_pix, nu)) * 1e6
    fg["tsz_150"] = np.asarray(eg.y_to_temperature(fg["tsz_150"], NU_150)) * 1e6

    # Subtract in-cap monopole so there is no step at cap edge
    in_cap = vis > 0
    for k in fg:
        fg[k] = fg[k] - fg[k][in_cap].mean() * vis
    return fg, n_halo_tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--nthreads", type=int, default=12)
    ap.add_argument("--cache-dir", type=Path, default=Path("/scratch/cdaley/narcissus-work/emulators-data/fg2048_cache"))
    args = ap.parse_args()
    nt = args.nthreads
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"Running survey-scale foreground bias study: nside={NSIDE}, lmax_cmb={LMAX_CMB}, lmax_out={LMAX_OUT}, n_seeds={args.n_seeds}, nt={nt}", flush=True)

    # CMB spectra from CAMB (cached)
    sp_path = args.cache_dir / f"camb_spectra_{LMAX_CMB}.npz"
    if sp_path.exists():
        sp = dict(np.load(sp_path))
    else:
        cl_u, cl_l, cl_k = camb_spectra(LMAX_CMB + 500)
        sp = {"cl_unl": cl_u, "cl_len": cl_l, "cl_kk": cl_k}
        np.savez(sp_path, **sp)

    zb = theory.distance_grid(COSMO, 0.0, Z_MAX, num=N_SHELLS)
    shells = theory.linear_windows(zb)
    cls_sh_path = args.cache_dir / f"shell_cls_{LMAX_SH}.npy"
    if cls_sh_path.exists():
        cls_sh = np.load(cls_sh_path)
    else:
        cls_sh = np.asarray(theory.shell_cls(COSMO, shells, lmax=LMAX_SH))
        np.save(cls_sh_path, cls_sh)

    z_halo = np.linspace(0.0, Z_MAX, 161)
    tinker_path = args.cache_dir / "tinker_tables.npz"
    if tinker_path.exists():
        tk = np.load(tinker_path)
        dens, bias = tk["dens"], tk["bias"]
    else:
        dens, bias = tinker_tables(LOG10_M, z_halo)
        np.savez(tinker_path, dens=dens, bias=bias)

    # Battaglia HaloTable (builds in <1s!)
    zg = np.expm1(np.linspace(0.0, math.log1p(Z_MAX + 0.2), 16))
    bat_table = bfy.halo_table(
        bfy.BATTAGLIA_PARAMS, COSMO, jnp.asarray(zg), jnp.geomspace(5e12, 5e15, 20), jnp.array([4.0]),
        proj_cutoff=150.0, model="battaglia", r=np.geomspace(1e-3, 120.0, 512), n_grid=2048,
    )
    z_tab = np.linspace(0.0, Z_MAX + 0.5, 2001)
    chi_tab = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_tab)))
    z_eff = np.array([float(w.zeff) for w in shells])
    w_lens = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells])
    chi_sh, hz_sh = lensing.flat_lcdm_background(jnp.asarray(z_eff), float(COSMO.omega_m))
    chi_cmb = float(lensing.flat_lcdm_background(jnp.asarray(1090.0), float(COSMO.omega_m))[0])

    vis = cap_map(NSIDE, CAP_DEG)
    win = apodized_cap(NSIDE, CAP_DEG, width_deg=2.0)
    w2 = float(np.mean(win**2))
    f_cap = float(np.mean(vis))

    # Instrument beam, noise, and QE responses
    ell = np.arange(LMAX_CMB + 1, dtype=np.float64)
    sig = math.radians(FWHM_ARCMIN / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ell * (ell + 1.0) * sig**2)
    nl_150 = np.full(LMAX_CMB + 1, math.radians(NOISE_UK_ARCMIN / 60.0) ** 2)
    nl_217 = np.full(LMAX_CMB + 1, math.radians(NOISE_217_UK_ARCMIN / 60.0) ** 2)
    cls_w = {"tt": sp["cl_len"][: LMAX_CMB + 1]}
    cls_t150 = {"tt": sp["cl_len"][: LMAX_CMB + 1] + nl_150 / bl**2}
    cls_t217 = {"tt": sp["cl_len"][: LMAX_CMB + 1] + nl_217 / bl**2}

    resp_tt, n0_tt = cmb.qe_response_n0(
        cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT, estimator="tt", nthreads=nt
    )
    r_psh, _, n0_psh = cmb.qe_hardened_response_n0(
        cls_w, cls_t150, profile_ell=None, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT, nthreads=nt
    )
    # Two-map cleaned-gradient responses (ideal clean at 150 GHz noise, and 217 GHz tSZ-nulled)
    resp_gc_id, n0_gc_id = cmb.qe_response_n0(
        cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
        estimator="tt", cls_total_grad=cls_t150, cls_total_cross=cls_t150, nthreads=nt,
    )
    resp_gc_217, n0_gc_217 = cmb.qe_response_n0(
        cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
        estimator="tt", cls_total_grad=cls_t217, cls_total_cross=cls_w, nthreads=nt,
    )

    # Profile-hardening template u_tsz from seed 0 (or analytic Battaglia sqrt(C_ell^tSZ))
    runs = []
    u_tsz = None
    r_prh = n0_prh = None

    for seed in range(args.n_seeds):
        seed_path = args.cache_dir / f"seed{seed:03d}.npz"
        if seed_path.exists():
            print(f"\n=== Seed {seed}: loaded cached {seed_path} ===", flush=True)
            runs.append(dict(np.load(seed_path)))
            continue

        ts = time.perf_counter()
        print(f"\n=== Seed {seed}/{args.n_seeds} ===", flush=True)
        k_lat, k_tail = jax.random.split(jax.random.fold_in(jax.random.key(seed), 0))
        lat = lognormal.white_noise_latents(k_lat, LMAX_SH, shape=(len(shells),))
        deltas = np.asarray(lognormal.lognormal_shells(
            jnp.asarray(cls_sh), lat, NSIDE, lmax=LMAX_SH, ncorr=3, nthreads=nt, dtype=jnp.float32
        ))
        del lat
        kappa = np.asarray(lensing.born_lensing(
            jnp.asarray(deltas), jnp.asarray(z_eff), jnp.asarray(w_lens), chi_sh, hz_sh, float(COSMO.omega_m),
            chi_cmb=chi_cmb, cl_cmb_full=jnp.asarray(sp["cl_kk"][: LMAX_SH + 1]),
            shell_cls=jnp.asarray(cls_sh), ncorr=3, tail_key=k_tail, lmax=LMAX_SH,
            nthreads=nt, return_shells=False,
        ).kappa_cmb, dtype=np.float64)
        print(f"  lognormal + Born kappa: {time.perf_counter()-ts:.1f}s, RSS={_peak_rss_gib():.1f} GiB", flush=True)

        fg, n_halo = _paint_foregrounds_seed(seed, deltas, shells, vis, z_halo, dens, bias, bat_table, z_tab, chi_tab, nt)

        # Galaxies (Euclid-like, b(z) = 1 + 0.8 z, 1/arcmin^2 in cap)
        k_cmb, k_n150, k_n217, k_gal = jax.random.split(jax.random.fold_in(jax.random.key(seed), 2), 4)
        zg_gal = np.linspace(0.0, Z_MAX, 400)
        nz_gal = (zg_gal / 0.64) ** 2 * np.exp(-((zg_gal / 0.64) ** 1.5))
        gal = clustering.sample_galaxies(
            deltas, shells, zg_gal, nz_gal, 1.0, k_gal, bias=lambda z: 1.0 + 0.8 * z, visibility=vis, nthreads=nt
        )
        counts = np.bincount(hp.ang2pix(NSIDE, gal.ra, gal.dec, lonlat=True), minlength=12 * NSIDE**2).astype(np.float64)
        n_gal = int(gal.ra.size)
        del gal, deltas
        gc.collect()

        nbar = counts[vis > 0].mean()
        g_alm = hp.map2alm(win * (counts / nbar - 1.0) * (vis > 0), lmax=LMAX_OUT, iter=1)
        k_alm = hp.map2alm(win * kappa, lmax=LMAX_OUT, iter=1)
        del counts

        # Foreground power spectra (full-sky normalized by f_cap)
        cl_fg = {k: hp.anafast(fg[k] * (vis > 0), lmax=LMAX_CMB, iter=0) / f_cap for k in fg}
        if u_tsz is None:
            # Smooth tSZ profile u_ell ~ sqrt(C_ell^tSZ), normalized to u_1500 = 1
            ell_c = np.arange(LMAX_CMB + 1, dtype=np.float64)
            cl_sm = np.convolve(np.maximum(cl_fg["tsz_150"], 1e-30), np.ones(41) / 41.0, mode="same")
            u_tsz = np.sqrt(cl_sm)
            u_tsz /= max(u_tsz[1500], 1e-30)
            u_tsz[:2] = 0.0
            r_prh, _, n0_prh = cmb.qe_hardened_response_n0(
                cls_w, cls_t150, profile_ell=u_tsz, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT, nthreads=nt
            )
            print(f"  PRH N0/N0_TT @ L=500: {n0_prh[500]/n0_tt[500]:.3f} | PSH: {n0_psh[500]/n0_tt[500]:.3f} | GC217: {n0_gc_217[500]/n0_tt[500]:.3f}", flush=True)

        # Lensed CMB + beam + noise
        lmax_unl = LMAX_CMB + 300
        alm_unl = cmb.cmb_alm(jnp.asarray(sp["cl_unl"][: lmax_unl + 1]), key=k_cmb, lmax=lmax_unl)
        t_len = np.asarray(cmb.lens_cmb(alm_unl, jnp.asarray(kappa), nside=NSIDE, lmax_cmb=lmax_unl, nthreads=nt))
        del alm_unl, kappa

        bl_j = jnp.asarray(bl)
        beamed = lambda m: np.asarray(cmb.observe_cmb_maps(jnp.asarray(m), beam_ell=bl_j, lmax=LMAX_CMB, nthreads=nt))
        n150 = np.asarray(cmb.gaussian_map(jnp.asarray(nl_150), NSIDE, key=k_n150, lmax=LMAX_CMB, dtype=jnp.float64, nthreads=nt))
        n217 = np.asarray(cmb.gaussian_map(jnp.asarray(nl_217), NSIDE, key=k_n217, lmax=LMAX_CMB, dtype=jnp.float64, nthreads=nt))
        obs0_150 = beamed(t_len) + n150
        obs0_217 = beamed(t_len) + n217
        del t_len, n150, n217

        b_tsz = beamed(fg["tsz_150"])
        b_cib150 = beamed(fg["cib_150"])
        b_rad150 = beamed(fg["radio_150"])
        b_all150 = b_tsz + b_cib150 + b_rad150
        b_no_tsz150 = b_cib150 + b_rad150
        b_fg217 = beamed(fg["cib_217"] + fg["radio_217"])
        del fg

        def cross(m):
            return hp.alm2cl(hp.map2alm(win * np.asarray(m), lmax=LMAX_OUT, iter=1), g_alm) / w2

        def qe_tt(m):
            return cross(cmb.reconstruct_cmb_lensing(
                jnp.asarray(m), cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                estimator="tt", beam_ell=bl_j, response=resp_tt, nside_out=NSIDE, nthreads=nt,
            ))

        def qe_psh(m):
            return cross(cmb.reconstruct_cmb_lensing_hardened(
                jnp.asarray(m), cls_w, cls_t150, profile_ell=None, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                beam_ell=bl_j, response_matrix=r_psh, nside_out=NSIDE, nthreads=nt,
            ))

        def qe_prh(m):
            return cross(cmb.reconstruct_cmb_lensing_hardened(
                jnp.asarray(m), cls_w, cls_t150, profile_ell=u_tsz, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                beam_ell=bl_j, response_matrix=r_prh, nside_out=NSIDE, nthreads=nt,
            ))

        def qe_gc_id(m, mg):
            return cross(cmb.reconstruct_cmb_lensing(
                jnp.asarray(m), cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                estimator="tt", beam_ell=bl_j, grad_map=jnp.asarray(mg), cls_total_grad=cls_t150,
                beam_grad_ell=bl_j, response=resp_gc_id, nside_out=NSIDE, nthreads=nt,
            ))

        def qe_gc_217(m, mg):
            return cross(cmb.reconstruct_cmb_lensing(
                jnp.asarray(m), cls_w, cls_t150, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                estimator="tt", beam_ell=bl_j, grad_map=jnp.asarray(mg), cls_total_grad=cls_t217,
                beam_grad_ell=bl_j, response=resp_gc_217, nside_out=NSIDE, nthreads=nt,
            ))

        res = dict(
            seed=seed, n_halo=n_halo, n_gal=n_gal, w2=w2,
            cl_kg_true=hp.alm2cl(k_alm, g_alm) / w2,
            cl_gg=hp.alm2cl(g_alm) / w2,
            cl_tsz_150=cl_fg["tsz_150"], cl_cib_150=cl_fg["cib_150"], cl_radio_150=cl_fg["radio_150"],
            cl_cib_217=cl_fg["cib_217"], cl_radio_217=cl_fg["radio_217"],
            n0_tt=n0_tt, n0_psh=n0_psh, n0_prh=n0_prh, n0_gc_id=n0_gc_id, n0_gc_217=n0_gc_217,
            # Plain TT
            tt_none=qe_tt(obs0_150),
            tt_tsz=qe_tt(obs0_150 + b_tsz),
            tt_cib=qe_tt(obs0_150 + b_cib150),
            tt_radio=qe_tt(obs0_150 + b_rad150),
            tt_all=qe_tt(obs0_150 + b_all150),
            tt_fgfg=qe_tt(b_all150),
            # Point-source hardened
            psh_none=qe_psh(obs0_150),
            psh_tsz=qe_psh(obs0_150 + b_tsz),
            psh_all=qe_psh(obs0_150 + b_all150),
            # Profile hardened (Battaglia tSZ profile)
            prh_none=qe_prh(obs0_150),
            prh_tsz=qe_prh(obs0_150 + b_tsz),
            prh_all=qe_prh(obs0_150 + b_all150),
            # Ideal cleaned gradient (no tSZ in gradient leg)
            gc_id_none=qe_gc_id(obs0_150, obs0_150),
            gc_id_tsz=qe_gc_id(obs0_150 + b_tsz, obs0_150),
            gc_id_all=qe_gc_id(obs0_150 + b_all150, obs0_150 + b_no_tsz150),
            # 217 GHz tSZ-nulled cleaned gradient
            gc_217_none=qe_gc_217(obs0_150, obs0_217),
            gc_217_tsz=qe_gc_217(obs0_150 + b_tsz, obs0_217),
            gc_217_all=qe_gc_217(obs0_150 + b_all150, obs0_217 + b_fg217),
        )
        np.savez(seed_path, **res)
        runs.append(res)
        print(f"  Seed {seed} finished in {time.perf_counter()-ts:.1f}s (RSS={_peak_rss_gib():.1f} GiB)", flush=True)
        gc.collect()

    # Aggregate across seeds
    edges = np.array([30, 60, 100, 160, 250, 400, 630, 1000, 1500, 2000])
    ell_o = np.arange(LMAX_OUT + 1)
    lc = np.sqrt(edges[:-1] * edges[1:])
    binned = lambda c: np.array([float(c[(ell_o >= a) & (ell_o < b)].mean()) for a, b in zip(edges[:-1], edges[1:])])
    ref = np.mean([binned(r["cl_kg_true"]) for r in runs], axis=0)

    # Integrated bias over 100 <= L < 1500
    sel_int = (ell_o >= 100) & (ell_o < 1500)
    ref_int = float(np.mean([r["cl_kg_true"][sel_int].sum() for r in runs]))

    terms = {
        "tt_tsz": lambda r: r["tt_tsz"] - r["tt_none"],
        "tt_cib": lambda r: r["tt_cib"] - r["tt_none"],
        "tt_radio": lambda r: r["tt_radio"] - r["tt_none"],
        "tt_all": lambda r: r["tt_all"] - r["tt_none"],
        "tt_fgfg": lambda r: r["tt_fgfg"],
        "tt_2TF": lambda r: r["tt_all"] - r["tt_none"] - r["tt_fgfg"],
        "psh_tsz": lambda r: r["psh_tsz"] - r["psh_none"],
        "psh_all": lambda r: r["psh_all"] - r["psh_none"],
        "prh_tsz": lambda r: r["prh_tsz"] - r["prh_none"],
        "prh_all": lambda r: r["prh_all"] - r["prh_none"],
        "gc_id_tsz": lambda r: r["gc_id_tsz"] - r["gc_id_none"],
        "gc_id_all": lambda r: r["gc_id_all"] - r["gc_id_none"],
        "gc_217_tsz": lambda r: r["gc_217_tsz"] - r["gc_217_none"],
        "gc_217_all": lambda r: r["gc_217_all"] - r["gc_217_none"],
    }

    # Foreground D_ell at ell = 3000
    ell_f = np.arange(LMAX_CMB + 1, dtype=np.float64)
    dl_3000 = {}
    for k in ("cl_tsz_150", "cl_cib_150", "cl_radio_150", "cl_cib_217", "cl_radio_217"):
        cl_m = np.mean([r[k] for r in runs], axis=0)
        sel3 = (ell_f >= 2950) & (ell_f <= 3000)
        dl_3000[k] = float(np.mean(ell_f[sel3] * (ell_f[sel3] + 1.0) / (2.0 * math.pi) * cl_m[sel3]))

    out = {
        "nside": NSIDE,
        "lmax_cmb": LMAX_CMB,
        "lmax_out": LMAX_OUT,
        "cap_deg": CAP_DEG,
        "n_seeds": len(runs),
        "n_halo_mean": float(np.mean([r["n_halo"] for r in runs])),
        "n_gal_mean": float(np.mean([r["n_gal"] for r in runs])),
        "L_edges": edges.tolist(),
        "L_centers": lc.tolist(),
        "cl_kg_true_binned": ref.tolist(),
        "recovered_over_true_tt_none": (np.mean([binned(r["tt_none"]) for r in runs], axis=0) / ref).tolist(),
        "dl_fg_at_3000_uK2": dl_3000,
        "n0_ratio_at_500": {
            "psh": float(runs[0]["n0_psh"][500] / runs[0]["n0_tt"][500]),
            "prh": float(runs[0]["n0_prh"][500] / runs[0]["n0_tt"][500]),
            "gc_id": float(runs[0]["n0_gc_id"][500] / runs[0]["n0_tt"][500]),
            "gc_217": float(runs[0]["n0_gc_217"][500] / runs[0]["n0_tt"][500]),
        },
        "terms": {},
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }

    print("\n=== Integrated fractional bias (100 <= L < 1500) ===", flush=True)
    for k, fn in terms.items():
        d_bin = np.array([binned(fn(r)) for r in runs]) / ref
        d_int = np.array([fn(r)[sel_int].sum() for r in runs]) / ref_int
        m_b = d_bin.mean(axis=0)
        e_b = d_bin.std(axis=0, ddof=1) / math.sqrt(len(runs)) if len(runs) > 1 else np.zeros_like(m_b)
        m_i = float(d_int.mean())
        e_i = float(d_int.std(ddof=1) / math.sqrt(len(runs))) if len(runs) > 1 else 0.0
        out["terms"][k] = {
            "frac_binned_mean": m_b.tolist(),
            "frac_binned_err": e_b.tolist(),
            "frac_int_100_1500_mean": m_i,
            "frac_int_100_1500_err": e_i,
        }
        print(f"  {k:14s}: {100*m_i:+6.2f}% +/- {100*e_i:4.2f}%", flush=True)

    print("Foreground D_ell at ell=3000 [uK^2]:", {k: round(v, 2) for k, v in dl_3000.items()}, flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)

    # 3-panel plot
    plt.style.use(str(STYLE))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0), sharey=False)

    # Panel 1: Components on plain TT
    ax = axes[0]
    for i, (k, lab, col) in enumerate([
        ("tt_tsz", "tSZ (Battaglia 12)", "C0"),
        ("tt_cib", "CIB (Shang 12)", "C1"),
        ("tt_radio", "Radio (< 5 mJy)", "C2"),
        ("tt_all", "All foregrounds", "k"),
    ]):
        d = out["terms"][k]
        ax.errorbar(lc * (1.0 + 0.025 * (i - 1.5)), 100 * np.asarray(d["frac_binned_mean"]),
                    100 * np.asarray(d["frac_binned_err"]), fmt="o-", color=col, ms=3.8, lw=1.3, label=lab)
    ax.axhline(0.0, color="k", ls="--", lw=0.7)
    ax.set(xscale="log", xlabel="Multipole $L$", ylabel=r"$\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$ [%]",
           title=r"Plain TT components ($\ell_{\max}=3000$)")
    ax.legend(fontsize=7.5)

    # Panel 2: Mitigation on tSZ alone
    ax = axes[1]
    for i, (k, lab, col, mk) in enumerate([
        ("tt_tsz", "Plain TT", "k", "o-"),
        ("psh_tsz", "Point-source hardened", "C0", "s-"),
        ("prh_tsz", "Profile hardened (tSZ)", "C2", "^-"),
        ("gc_id_tsz", "Cleaned gradient (ideal)", "C1", "d--"),
        ("gc_217_tsz", "Cleaned gradient (217 GHz)", "C3", "v-"),
    ]):
        d = out["terms"][k]
        ax.errorbar(lc * (1.0 + 0.02 * (i - 2.0)), 100 * np.asarray(d["frac_binned_mean"]),
                    100 * np.asarray(d["frac_binned_err"]), fmt=mk, color=col, ms=3.8, lw=1.3, label=lab)
    ax.axhline(0.0, color="k", ls="--", lw=0.7)
    ax.set(xscale="log", xlabel="Multipole $L$", ylabel=r"$\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$ [%]",
           title="tSZ bias mitigation")
    ax.legend(fontsize=7.2)

    # Panel 3: Mitigation on ALL foregrounds (tSZ + CIB + radio)
    ax = axes[2]
    for i, (k, lab, col, mk) in enumerate([
        ("tt_all", "Plain TT", "k", "o-"),
        ("psh_all", "Point-source hardened", "C0", "s-"),
        ("prh_all", "Profile hardened (tSZ)", "C2", "^-"),
        ("gc_id_all", "Cleaned gradient (tSZ-free)", "C1", "d--"),
        ("gc_217_all", "Cleaned gradient (217 GHz)", "C3", "v-"),
    ]):
        d = out["terms"][k]
        ax.errorbar(lc * (1.0 + 0.02 * (i - 2.0)), 100 * np.asarray(d["frac_binned_mean"]),
                    100 * np.asarray(d["frac_binned_err"]), fmt=mk, color=col, ms=3.8, lw=1.3, label=lab)
    ax.axhline(0.0, color="k", ls="--", lw=0.7)
    ax.set(xscale="log", xlabel="Multipole $L$", ylabel=r"$\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$ [%]",
           ylim=(-28.0, 12.0), title="All foregrounds (tSZ + CIB + radio)")
    ax.legend(fontsize=7.2, loc="lower right")

    fig.suptitle(r"Survey-scale foreground bias on $C_L^{\hat\kappa g}$ (nside = 2048, $\ell_{\max}^{\rm CMB}=3000$, 150 GHz, calibrated Battaglia tSZ)", y=1.01)
    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_OUT}", flush=True)


if __name__ == "__main__":
    main()
