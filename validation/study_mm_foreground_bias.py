"""The bias that tSZ, CIB and radio sources at 150 GHz put in CMB-lensing x galaxy-density cross-spectra.

One realization: lognormal matter shells to z = 4, the Born CMB convergence (plus a Gaussian tail beyond
the shells), a lensed CMB, halos from `sample_halo_galaxies` in a polar cap, their CIB, radio and tSZ
temperature at 150 GHz from `fields.extragalactic` and `fields.baryonify`, an observed map with beam and
noise, the temperature quadratic estimator, and a galaxy-density map from `sample_galaxies` in the same cap.
The foreground bias is `kappa_hat[T + fg] x g - kappa_hat[T] x g` on the same CMB, noise and galaxies,
split into its two parts, `2 Q(T, fg)` and `Q(fg, fg)`, and repeated with the point-source-hardened
estimator.

    python validation/study_mm_foreground_bias.py run <first seed> <number of seeds>
    python validation/study_mm_foreground_bias.py plot

Writes one `.npz` per seed under `$DATA/bias/`, then `validation/results/extragalactic_bias.json` and
`docs/figures/extragalactic_bias.png`. A realization runs as separate processes (`fields`, `foregrounds` once
per shell, `qe`), each under 4 GB on 2 threads.
"""

from __future__ import annotations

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
from narcissus.fields import cmb, lensing, lognormal, sht
from narcissus.fields import extragalactic as eg
from narcissus.galaxies import clustering

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_extragalactic import (  # noqa: E402
    _rss_mb,
    halo_table_by_z,
    m200m_to_m200c,
    paint_bucketed,
)

DATA = Path(os.environ.get("DATA", "/mnt/cail/tmp/narcissus-builds/mm-foregrounds")) / "bias"
ROOT = Path(__file__).resolve().parents[1]
NT = 2
NSIDE, LMAX_SH = 1024, 2048
LMAX_CMB, LMIN_CMB, LMAX_OUT = 2500, 30, 1500
NU = 150.0
S_CUT = 5e-3  # Jy: point sources brighter than this are removed (perfect subtraction)
CAP_DEG = 30.0  # polar cap of the halos and galaxies, f_sky = 0.067
NOISE_UK_ARCMIN, FWHM_ARCMIN = 6.0, 1.4
COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
LOG10_M = np.arange(12.05, 15.6, 0.1)  # halo mass bins (M_200m), Websky's lower limit
Z_MAX = 4.0
N_SHELLS = 12  # shell edges to Z_MAX: 11 shells (24 at nside 1024 exceed 4 GB)
CHUNK = 300_000  # halos per block of CIB and radio draws (about 1.5e6 CIB sources)


def camb_spectra(lmax):
    import camb

    pars = camb.set_params(H0=100 * float(COSMO.h), ombh2=float(COSMO.omega_b) * float(COSMO.h) ** 2,
                           omch2=(float(COSMO.omega_m) - float(COSMO.omega_b)) * float(COSMO.h) ** 2, mnu=0.0,
                           ns=float(COSMO.n_s), As=2.1e-9, lmax=lmax + 300, lens_potential_accuracy=2,
                           WantTransfer=True)
    pars.InitPower.set_params(As=2.1e-9 * (0.81 / camb.get_results(pars).get_sigma8_0()) ** 2, ns=0.965)
    res = camb.get_results(pars)
    p = res.get_cmb_power_spectra(pars, lmax=lmax, CMB_unit="muK", raw_cl=True)
    ell = np.arange(lmax + 1)
    kk = (0.5 * ell * (ell + 1)) ** 2 * res.get_lens_potential_cls(lmax=lmax, raw_cl=True)[:, 0]
    return p["unlensed_scalar"][:, 0], p["lensed_scalar"][:, 0], kk


def tinker_tables(log10_mass, z_halo):
    """Tinker et al. (2008) `dn/dlog10 M` (Mpc^-3) and Tinker et al. (2010) bias for `M_200m`, shape `(Z, M)`."""
    h = float(COSMO.h)
    rho_m = float(COSMO.omega_m) * clustering._RHO_CRIT_H2 * h**2
    k = np.geomspace(1e-4, 100.0, 4000)
    lnm = np.log(10**log10_mass)
    radius = (3 * np.exp(lnm) / (4 * math.pi * rho_m)) ** (1 / 3)
    x = k[None] * radius[:, None]
    w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    y = math.log10(200.0)
    dens, bias = [], []
    for z in z_halo:
        pk = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.asarray(z)))
        sigma = np.sqrt(np.trapezoid(k**3 * pk * w**2 / (2 * math.pi**2), np.log(k), axis=1))
        dlninv = -np.gradient(np.log(sigma), lnm)
        alpha = 10 ** (-((0.75 / math.log10(200 / 75)) ** 1.2))
        a_, a, b, c = 0.186 * (1 + z) ** -0.14, 1.47 * (1 + z) ** -0.06, 2.57 * (1 + z) ** -alpha, 1.19
        f = a_ * ((sigma / b) ** -a + 1) * np.exp(-c / sigma**2)
        dens.append(math.log(10) * f * rho_m / np.exp(lnm) * dlninv)
        nu = 1.686 / sigma
        big_a = 1 + 0.24 * y * math.exp(-((4 / y) ** 4))
        small_a = 0.44 * y - 0.88
        big_c = 0.019 + 0.107 * y + 0.19 * math.exp(-((4 / y) ** 4))
        bias.append(1 - big_a * nu**small_a / (nu**small_a + 1.686**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4)
    return np.array(dens), np.array(bias)


def shells_and_spectra():
    """Radial windows of the matter shells and the CMB spectra (uK^2), cached in `$DATA/bias/spectra.npz`."""
    zb = theory.distance_grid(COSMO, 0.0, Z_MAX, num=N_SHELLS)
    f = DATA / "spectra.npz"
    if not f.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez(f, **dict(zip(("cl_unl", "cl_len", "cl_kk"), camb_spectra(LMAX_CMB + 500))))
    return theory.linear_windows(zb), dict(np.load(f))


def cached(name, fn):
    """`fn()`, pickled to `$DATA/bias/<name>.pkl` on the first call and read back after."""
    import pickle

    f = DATA / f"{name}.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(fn()))
    return pickle.loads(f.read_bytes())


def cap_map(nside, deg):
    theta, _ = hp.pix2ang(nside, np.arange(12 * nside**2))
    return (theta < math.radians(deg)).astype(np.float64)


def apodized_cap(nside, deg, width_deg=2.0):
    theta, _ = hp.pix2ang(nside, np.arange(12 * nside**2))
    x = np.clip((math.radians(deg) - theta) / math.radians(width_deg), 0, 1)
    return x - np.sin(2 * math.pi * x) / (2 * math.pi)


def foregrounds(s, sh, delta, key, vis):
    """CIB, radio and tSZ temperature (uK) at 150 GHz from the halos of shell `s`, drawn in the cap."""
    fg = {k: np.zeros(12 * NSIDE**2) for k in ("cib", "radio", "tsz")}
    z_halo = np.linspace(0.0, Z_MAX, 161)
    dens, bias = cached("tinker", lambda: tinker_tables(LOG10_M, z_halo))
    zg = np.expm1(np.linspace(0.0, math.log1p(Z_MAX + 0.2), 10))
    table = cached("tsz_table", lambda: halo_table_by_z(zg, np.geomspace(5e12, 5e15, 14), np.array([1.5, 2.5, 3.5, 4.5, 6.0])))
    z_tab = np.linspace(0.0, Z_MAX + 0.5, 2001)
    chi_tab = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_tab)))
    hod = dict(log10_m_min=-10.0, sigma_log10_m=1.0, log10_m0=30.0, log10_m1=31.0, alpha_sat=1.0)
    k_s = jax.random.fold_in(key, s)
    rng = np.random.default_rng(int(jax.random.randint(k_s, (), 0, 2**31 - 1)))
    cat = clustering.sample_halo_galaxies(delta[None], [sh], COSMO, z_halo, LOG10_M, dens, bias, k_s, visibility=vis, nthreads=NT, **hod)
    theta, phi, z = np.radians(90.0 - cat.dec), np.radians(cat.ra), cat.z
    M = cat.halo_mass * 10 ** rng.uniform(-0.05, 0.05, cat.ra.size)  # spread masses within their 0.1 dex bin
    del cat
    n_halo = M.size
    n_sat = n_rad = 0
    print(f"  shell {s}: {M.size} halos drawn, {_rss_mb()} MB", flush=True)
    for c, lo in enumerate(range(0, M.size, CHUNK)):
        k_c = jax.random.fold_in(k_s, c)
        sl = slice(lo, lo + CHUNK)
        chi = np.interp(z[sl], z_tab, chi_tab)
        src = eg.cib_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
        fg["cib"] += paint_bucketed(NSIDE, lambda q: eg.cib_flux(eg.CIB_PARAMS, q, NU), src,
                                    eg.point_pixels(NSIDE, src.theta, src.phi), S_CUT)
        n_sat += src.theta.size - src.n_cen
        del src
        rs = eg.radio_sources(k_c, COSMO, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
        if rs.theta.size:
            fg["radio"] += paint_bucketed(NSIDE, lambda q: eg.radio_flux(eg.RADIO_PARAMS, q, NU), rs,
                                          eg.point_pixels(NSIDE, rs.theta, rs.phi), S_CUT)
            n_rad += rs.theta.size
        del rs
        print(f"    block {c}: {_rss_mb()} MB", flush=True)
    big = M > 8e12  # M_200m; M_200c > 1e13 is selected below
    if big.any():
        Mc = m200m_to_m200c(M[big], z[big])
        keep = Mc > 1e13
        tb, pb, zb, Mc = theta[big][keep], phi[big][keep], z[big][keep], Mc[keep]
        c = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(zb), float(COSMO.h)))
        for lo in range(0, Mc.size, CHUNK // 10):
            sl = slice(lo, lo + CHUNK // 10)
            pairs = bfy.halo_pairs(COSMO, NSIDE, tb[sl], pb[sl], zb[sl], Mc[sl], epsilon_max=5.0, min_pixels=0)
            fg["tsz"] += np.asarray(bfy.paint_shell(pairs, table, jnp.asarray(zb[sl]), jnp.asarray(Mc[sl]),
                                                    jnp.asarray(c[sl]), field="y"))
            del pairs
            jax.clear_caches()  # each block has its own array sizes; cached executables would pile up
    print(f"  shell {s}: {n_sat} CIB satellites, {n_rad} radio, {_rss_mb()} MB", flush=True)
    fg["cib"] = np.asarray(eg.intensity_to_temperature(fg["cib"], NU)) * 1e6
    fg["radio"] = np.asarray(eg.intensity_to_temperature(fg["radio"], NU)) * 1e6
    fg["tsz"] = np.asarray(eg.y_to_temperature(fg["tsz"], NU)) * 1e6
    return fg, n_halo


def stage_fields(seed):
    """Lognormal shells (to `$DATA/bias/deltas.npy`) and the Born CMB convergence (to `kappa.npy`)."""
    t0 = time.perf_counter()
    shells, sp = shells_and_spectra()
    k_lat, k_tail = jax.random.split(jax.random.fold_in(jax.random.key(seed), 0))
    cls = np.asarray(theory.shell_cls(COSMO, shells, lmax=LMAX_SH))
    z_eff = np.array([float(w.zeff) for w in shells])
    w_lens = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells])
    chi, hz = lensing.flat_lcdm_background(jnp.asarray(z_eff), float(COSMO.omega_m))
    chi_cmb = float(lensing.flat_lcdm_background(jnp.asarray(1090.0), float(COSMO.omega_m))[0])
    lat = lognormal.white_noise_latents(k_lat, LMAX_SH, shape=(len(shells),))
    deltas = lognormal.lognormal_shells(cls, lat, NSIDE, lmax=LMAX_SH, ncorr=3, nthreads=NT, dtype=jnp.float32)
    del lat
    kappa = lensing.born_lensing(deltas, jnp.asarray(z_eff), jnp.asarray(w_lens), chi, hz, float(COSMO.omega_m),
                                 chi_cmb=chi_cmb, cl_cmb_full=jnp.asarray(sp["cl_kk"][: LMAX_SH + 1]),
                                 shell_cls=jnp.asarray(cls), ncorr=3, tail_key=k_tail, lmax=LMAX_SH,
                                 nthreads=NT, return_shells=False).kappa_cmb
    np.save(DATA / "deltas.npy", np.asarray(deltas))
    np.save(DATA / "kappa.npy", np.asarray(kappa, np.float64))
    print(f"shells and kappa: {time.perf_counter() - t0:.0f} s, {_rss_mb()} MB", flush=True)


def stage_foregrounds(seed, s):
    """CIB, radio and tSZ maps at 150 GHz from the halos of shell `s` (to `$DATA/bias/fg<s>.npz`).

    One process per shell: memory creeps up over a long loop of host-side draws, so each shell starts empty.
    """
    t0 = time.perf_counter()
    shells, _ = shells_and_spectra()
    delta = np.array(np.load(DATA / "deltas.npy", mmap_mode="r")[s])
    fg, n_halo = foregrounds(s, shells[s], delta, jax.random.fold_in(jax.random.key(seed), 1), cap_map(NSIDE, CAP_DEG))
    np.savez(DATA / f"fg{s:02d}.npz", n_halo=n_halo, **{k: v.astype(np.float32) for k, v in fg.items()})
    print(f"foregrounds, shell {s}: {n_halo} halos, {time.perf_counter() - t0:.0f} s, {_rss_mb()} MB", flush=True)


def stage_qe(seed):
    """Galaxies, the observed CMB, the plain and hardened TT estimators, and the cross-spectra (to `seed<N>.npz`)."""
    t0 = time.perf_counter()
    shells, sp = shells_and_spectra()
    k_cmb, k_noise, k_gal = jax.random.split(jax.random.fold_in(jax.random.key(seed), 2), 3)
    kappa = np.load(DATA / "kappa.npy")
    parts = [np.load(DATA / f"fg{s:02d}.npz") for s in range(len(shells))]
    vis = cap_map(NSIDE, CAP_DEG)
    # the monopole is unobservable; removing the in-cap mean also removes the step at the cap edge
    fg = {k: (m := sum(p[k].astype(np.float64) for p in parts)) - m[vis > 0].mean() * vis for k in ("cib", "radio", "tsz")}
    n_halo = sum(int(p["n_halo"]) for p in parts)
    del parts

    # galaxies: a Euclid-like n(z) with b(z) = 1 + 0.8 z, 1 per arcmin^2, in the cap
    zg = np.linspace(0.0, Z_MAX, 400)
    nz = (zg / 0.64) ** 2 * np.exp(-((zg / 0.64) ** 1.5))
    gal = clustering.sample_galaxies(np.load(DATA / "deltas.npy", mmap_mode="r"), shells, zg, nz, 1.0, k_gal,
                                     bias=lambda z: 1.0 + 0.8 * z, visibility=vis, nthreads=NT)
    counts = np.bincount(hp.ang2pix(NSIDE, gal.ra, gal.dec, lonlat=True), minlength=12 * NSIDE**2).astype(np.float64)
    n_gal = gal.ra.size
    del gal
    nbar = counts[vis > 0].mean()
    win = apodized_cap(NSIDE, CAP_DEG)
    g_alm = hp.map2alm(win * (counts / nbar - 1.0) * (vis > 0), lmax=LMAX_OUT, iter=1)
    k_alm = hp.map2alm(win * kappa, lmax=LMAX_OUT, iter=1)
    w2 = np.mean(win**2)
    print(f"galaxies: {n_gal}, {time.perf_counter() - t0:.0f} s, {_rss_mb()} MB", flush=True)

    # CMB, observation and the temperature quadratic estimator
    lmax_unl = LMAX_CMB + 300
    alm_unl = cmb.cmb_alm(jnp.asarray(sp["cl_unl"][: lmax_unl + 1]), key=k_cmb, lmax=lmax_unl)
    t_len = cmb.lens_cmb(alm_unl, jnp.asarray(kappa), nside=NSIDE, lmax_cmb=lmax_unl, nthreads=NT)
    del alm_unl, kappa
    ell = np.arange(LMAX_CMB + 1)
    sig = math.radians(FWHM_ARCMIN / 60) / math.sqrt(8 * math.log(2))
    bl = np.exp(-0.5 * ell * (ell + 1) * sig**2)
    nl = np.full(LMAX_CMB + 1, math.radians(NOISE_UK_ARCMIN / 60) ** 2)
    cls_w = {"tt": sp["cl_len"][: LMAX_CMB + 1]}
    cls_t = {"tt": sp["cl_len"][: LMAX_CMB + 1] + nl / bl**2}
    resp, n0 = cmb.qe_response_n0(cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT,
                                  estimator="tt", nthreads=NT)
    noise = cmb.gaussian_map(jnp.asarray(nl), NSIDE, key=k_noise, lmax=LMAX_CMB, dtype=jnp.float64, nthreads=NT)
    fg_tot = fg["cib"] + fg["radio"] + fg["tsz"]
    r_mat, r_bh, n0_bh = cmb.qe_hardened_response_n0(cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB,
                                                     lmax_out=LMAX_OUT, nthreads=NT)
    beamed = lambda m: np.asarray(cmb.observe_cmb_maps(jnp.asarray(m), beam_ell=jnp.asarray(bl), lmax=LMAX_CMB,
                                                       nthreads=NT))
    obs0 = beamed(t_len) + np.asarray(noise)
    del t_len, noise

    def cross(m):
        return hp.alm2cl(hp.map2alm(win * np.asarray(m), lmax=LMAX_OUT, iter=1), g_alm) / w2

    def qe(m):
        return cross(cmb.reconstruct_cmb_lensing(m, cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB,
                                                 lmax_out=LMAX_OUT, estimator="tt", beam_ell=jnp.asarray(bl),
                                                 response=resp, nside_out=NSIDE, nthreads=NT))

    def qe_bh(m):
        return cross(cmb.reconstruct_cmb_lensing_hardened(
            m, cls_w, cls_t, lmax_cmb=LMAX_CMB, lmin_cmb=LMIN_CMB, lmax_out=LMAX_OUT, beam_ell=jnp.asarray(bl),
            response_matrix=r_mat, nside_out=NSIDE, nthreads=NT))

    out = dict(seed=seed, n_halo=n_halo, n_gal=n_gal, w2=w2, resp=resp, n0=n0, n0_bh=n0_bh,
               cl_kg_true=hp.alm2cl(k_alm, g_alm) / w2, cl_gg=hp.alm2cl(g_alm) / w2,
               cl_fg=np.stack([hp.anafast(fg[k] * (vis > 0), lmax=LMAX_CMB) / vis.mean() for k in ("cib", "radio", "tsz")]))
    out["cl_kg_none"] = qe(obs0)
    for name in ("tsz", "cib", "radio"):
        out[f"cl_kg_{name}"] = qe(obs0 + beamed(fg[name]))
    fg_obs = beamed(fg_tot)
    out["cl_kg_all"] = qe(obs0 + fg_obs)
    out["cl_kg_fgfg"] = qe(fg_obs)
    out["cl_kg_bh_none"] = qe_bh(obs0)
    out["cl_kg_bh_all"] = qe_bh(obs0 + fg_obs)
    np.savez(DATA / f"seed{seed:03d}.npz", **out)
    print(f"QE and spectra: {time.perf_counter() - t0:.0f} s, {_rss_mb()} MB", flush=True)


def run(seed):
    """The three stages, each in its own process so that each starts with empty memory."""
    import subprocess

    py = lambda *a: subprocess.run([sys.executable, __file__, *map(str, a)], check=True)
    py("fields", seed)
    for s in range(N_SHELLS - 1):
        py("foregrounds", seed, s)
    py("qe", seed)
    print(f"seed {seed} done", flush=True)


def plot():
    """Bias of `kappa_hat x g` from each foreground, binned in L, mean and error of the mean over seeds."""
    import matplotlib.pyplot as plt

    files = sorted(DATA.glob("seed*.npz"))
    runs = [dict(np.load(f)) for f in files]
    edges = np.array([30, 60, 100, 160, 250, 400, 630, 1000, 1500])
    ell = np.arange(LMAX_OUT + 1)
    lc = np.sqrt(edges[:-1] * edges[1:])
    binned = lambda c: np.array([c[(ell >= a) & (ell < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    ref = np.mean([binned(r["cl_kg_true"]) for r in runs], axis=0)
    terms = {
        "tsz": lambda r: r["cl_kg_tsz"] - r["cl_kg_none"],
        "cib": lambda r: r["cl_kg_cib"] - r["cl_kg_none"],
        "radio": lambda r: r["cl_kg_radio"] - r["cl_kg_none"],
        "all": lambda r: r["cl_kg_all"] - r["cl_kg_none"],
        "all_fgfg": lambda r: r["cl_kg_fgfg"],
        "all_2TF": lambda r: r["cl_kg_all"] - r["cl_kg_none"] - r["cl_kg_fgfg"],
        "all_hardened": lambda r: r["cl_kg_bh_all"] - r["cl_kg_bh_none"],
    }
    out = {"n_seeds": len(runs), "L_edges": edges.tolist(), "n_halo_mean": float(np.mean([r["n_halo"] for r in runs])),
           "cl_kg_true_binned": ref.tolist(),
           "recovered_over_true_none": (np.mean([binned(r["cl_kg_none"]) for r in runs], 0) / ref).tolist()}
    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, fn in terms.items():
        d = np.array([binned(fn(r)) for r in runs]) / ref
        m, e = d.mean(0), d.std(0, ddof=1) / math.sqrt(len(runs)) if len(runs) > 1 else np.zeros(d.shape[1])
        out[k] = {"frac_mean": m.tolist(), "frac_err": e.tolist()}
        if k in ("tsz", "cib", "radio", "all", "all_hardened"):
            ax[0].errorbar(lc * (1 + 0.02 * len(ax[0].lines)), m, e, marker=".", capsize=0,
                           label={"tsz": "tSZ", "cib": "CIB", "all": "all, plain QE", "all_hardened": "all, point-source hardened"}.get(k, k))
        if k in ("all", "all_fgfg", "all_2TF"):
            ax[1].errorbar(lc * (1 + 0.02 * len(ax[1].lines)), m, e, marker=".", capsize=0,
                           label={"all": "total", "all_fgfg": r"$Q(f, f)$: $\langle f f g\rangle$", "all_2TF": r"$2Q(T, f)$: $\langle f \kappa g\rangle$"}[k])
    for a in ax:
        a.axhline(0, color="k", lw=0.6)
        a.set(xscale="log", xlabel="$L$", ylabel=r"$\Delta C_L^{\hat\kappa g} / C_L^{\kappa g}$")
        a.legend(fontsize=8)
    ax[0].set_title("Foreground bias at 150 GHz, by component")
    ax[1].set_title("All foregrounds, plain TT QE, by term")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "extragalactic_bias.png", dpi=150)
    (ROOT / "validation" / "results" / "extragalactic_bias.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for s in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
            run(s)
    elif sys.argv[1] == "plot":
        plot()
    else:
        globals()[f"stage_{sys.argv[1]}"](*map(int, sys.argv[2:]))
