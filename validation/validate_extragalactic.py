"""Validate `fields.extragalactic` against XGPaint.jl and the Websky maps.

Sections (run one at a time, each under a 4 GB cap):

- `prep`: a 1-in-`STRIDE` subsample of the Websky halo catalog, written for `xgpaint_reference.jl`.
- `xgpaint`: fluxes and maps against XGPaint run on that subsample (`validation/xgpaint_reference.jl`),
  first with XGPaint's own draws (exact comparison), then with independent draws (statistics).
- `websky`: the full Websky catalog (8.6e8 halos) painted at 143 GHz, against the Websky v0.4 CIB and
  radio maps; Compton-y from `baryonify.paint_shell` against the Websky tSZ map.
- `grad`: gradients of the painted maps against finite differences.

    python validation/validate_extragalactic.py <section>

Data: `$DATA` (default /mnt/cail/tmp/narcissus-builds/mm-foregrounds) holds `websky/halos.pksc` and
the Websky maps from https://mocks.cita.utoronto.ca/data/websky/v0.0/.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import ducc0
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import extragalactic as eg

DATA = Path(os.environ.get("DATA", "/mnt/cail/tmp/narcissus-builds/mm-foregrounds"))
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
NTHREADS = 2
STRIDE = 400
NSIDE_REF = 1024

# Websky cosmology (websky/cosmology.py)
H, OM, OB = 0.68, 0.31, 0.049
COSMO = theory.Cosmology(omega_m=OM, omega_b=OB, h=H, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
RHO_M = 2.775e11 * OM * H**2  # Msun / Mpc^3, as websky/readhalos.py


def websky_z_of_chi():
    """Websky's own `z(chi)` (websky/cosmology.py: flat LCDM without radiation)."""
    za = np.linspace(0.0, 6.0, 100000)
    hz = 100 * H * np.sqrt(OM * (1 + za) ** 3 + 1 - OM)
    chia = np.cumsum(3e5 / hz) * (za[1] - za[0])
    return lambda chi: np.interp(chi, chia, za)


def pksc(start=0, stop=None, step=1):
    """Halo positions (comoving Mpc) and `M_200m` (solar masses) from `halos.pksc`, sorted by mass."""
    f = DATA / "websky" / "halos.pksc"
    n = int(np.fromfile(f, count=1, dtype=np.int32)[0])
    cat = np.memmap(f, dtype=np.float32, mode="r", offset=12, shape=(n, 10))
    rows = np.asarray(cat[start : (stop or n) : step])
    return rows[:, :3].astype(np.float64), 4 * math.pi / 3 * RHO_M * rows[:, 6].astype(np.float64) ** 3


def n_halos():
    return int(np.fromfile(DATA / "websky" / "halos.pksc", count=1, dtype=np.int32)[0])


def _rss_mb():
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) // 1024


def _sky(theta, phi):
    """XGPaint's colatitude and longitude (radians) as `ra`, `dec` in degrees."""
    return {"ra": np.degrees(phi), "dec": 90.0 - np.degrees(theta)}


def paint_bucketed(nside, flux_fn, src, pix, s_max=np.inf):
    """The intensity map (Jy/sr) of `paint_points(nside, pix, flux_fn(src))`, in NumPy, chunk by chunk.

    Sources brighter than `s_max` (Jy) are left out, as if masked and subtracted.

    Eager JAX caches one executable per array shape, so the fluxes are computed on arrays padded to a
    power of two: the chunks of a long loop then share a handful of shapes and memory stays flat.
    """
    n = pix.size
    m = max(1 << 16, 1 << (n - 1).bit_length())
    pad = lambda a: np.pad(a, [(0, m - n)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    fields = {f.name: pad(getattr(src, f.name)) for f in dataclasses.fields(src)
              if isinstance(getattr(src, f.name), np.ndarray) and getattr(src, f.name).shape[:1] == (n,)}
    flux = np.asarray(flux_fn(dataclasses.replace(src, **fields)))[:n]
    flux = np.where(flux < s_max, flux, 0.0)
    npix = 12 * nside**2
    return np.bincount(pix, flux, npix) * (npix / (4 * math.pi))


def write(name, results):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"extragalactic_{name}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def cl(m, lmax):
    import healpy as hp

    return hp.anafast(np.asarray(m, np.float64), lmax=lmax, iter=1)


def section_prep():
    pos, M = pksc(step=STRIDE)
    out = DATA / "halos_sub.npz"
    np.savez(out, pos=pos, mass=M)
    print(f"{M.size} halos, M from {M.min():.3e} to {M.max():.3e}, written to {out}")


def _lf_uniform(L, m, n, L_b, L_min):
    """The uniform latent that `extragalactic._broken_power_law` maps to luminosity `L` (its inverse)."""
    if abs(n) < 1e-8:
        x = np.where(L < L_b, np.log(L / L_min), ((L / L_b) ** m - 1) / m - np.log(L_min / L_b))
        return x / (-1 / m + np.log(L_b / L_min))
    x = np.where(L < L_b, (L**n - L_min**n) / (L_b**n * n), (((L / L_b) ** m - 1) * n / m + 1 - (L_min / L_b) ** n) / n)
    return x * m * n / (m - L_b**-n * L_min**n * m - n)


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


FREQS = (143, 150, 545)


def section_xgpaint():
    ref = np.load(DATA / "xgpaint_ref.npz")
    sub = np.load(DATA / "halos_sub.npz")
    M = sub["mass"]
    p = {**eg.CIB_PARAMS, "L0": eg.XGPAINT_L0}  # XGPaint's own normalisation
    out = {"n_halos": int(M.size), "nside": NSIDE_REF}
    x_units = p["L0"] * 92.0

    # 1. CIB with XGPaint's own draws: fluxes and maps
    cen = eg.CIBSources(**_sky(ref["cib_theta_cen"], ref["cib_phi_cen"]), z=ref["cib_redshift_cen"],
                        chi=ref["cib_dist_cen"], mass=M, host=np.arange(M.size), n_cen=M.size)
    sat = eg.CIBSources(**_sky(ref["cib_theta_sat"], ref["cib_phi_sat"]), z=ref["cib_redshift_sat"],
                        chi=ref["cib_dist_sat"], mass=ref["cib_m_sat"], host=np.zeros(0, int), n_cen=0)
    pix = eg.point_pixels(NSIDE_REF, np.concatenate([cen.ra, sat.ra]), np.concatenate([cen.dec, sat.dec]))
    out["cib_pixel_mismatch"] = int(np.sum(pix != np.concatenate([ref["cib_hp_ind_cen"], ref["cib_hp_ind_sat"]]) - 1))
    for nu in FREQS:
        fc, fs = eg.cib_flux(p, cen, nu), eg.cib_flux(p, sat, nu)
        m = eg.paint_points(NSIDE_REF, pix, jnp.concatenate([fc, fs]))
        out[f"cib_{nu}"] = {
            "flux_cen_rel": _rel(fc, x_units * ref[f"cib_flux_cen_{nu}"]),
            "flux_sat_rel": _rel(fs, x_units * ref[f"cib_flux_sat_{nu}"]),
            "map_rel": _rel(m, x_units * ref[f"cib_map_{nu}"]),
            "map_pixels_off_1e-6": int(np.sum(np.abs(m - x_units * ref[f"cib_map_{nu}"]) > 1e-6 * np.abs(m))),
            "mean_Jy_sr": float(jnp.mean(m)),
        }

    del cen, sat, pix

    # 2. radio with XGPaint's own draws
    rp = eg.RADIO_PARAMS
    keep = M > rp["min_mass"]
    th, ph, z, chi = (ref["radio_" + k] for k in ("theta", "phi", "redshift", "dist"))
    n1, n2 = ref["radio_nsources_I"], ref["radio_nsources_II"]
    h1, h2 = np.repeat(np.arange(th.size), n1), np.repeat(np.arange(th.size), n2)
    host = np.concatenate([h1, h2])
    u = np.concatenate([_lf_uniform(ref["radio_L_I_151"], rp["I_m"], rp["I_n"], rp["I_L_b"], rp["I_L_min"]),
                        _lf_uniform(ref["radio_L_II_151"], rp["II_m"], rp["II_n"], rp["II_L_b"], rp["II_L_min"])])
    rs = eg.RadioSources(**_sky(th[host], ph[host]), z=z[host], chi=chi[host],
                         fr2=np.concatenate([np.zeros(h1.size, bool), np.ones(h2.size, bool)]), u_lum=u,
                         a=np.concatenate([ref["radio_a_coeff_I"], ref["radio_a_coeff_II"]]),
                         cos_view=np.concatenate([ref["radio_costheta_I"], ref["radio_costheta_II"]]), host=host)
    rpix = eg.point_pixels(NSIDE_REF, rs.ra, rs.dec)
    lf_u = ref["lf_u"]
    out["radio_lf_rel"] = max(
        _rel(eg._broken_power_law(jnp.asarray(lf_u), rp[k + "_m"], rp[k + "_n"], rp[k + "_L_b"], rp[k + "_L_min"]),
             ref["lf_" + k]) for k in ("I", "II"))
    out["n_radio_sources"] = int(host.size)
    for nu in FREQS:
        f = eg.radio_flux(rp, rs, nu)
        m = eg.paint_points(NSIDE_REF, rpix, f)
        out[f"radio_{nu}"] = {
            "flux_rel": _rel(f, np.concatenate([ref[f"radio_flux_I_{nu}"], ref[f"radio_flux_II_{nu}"]])),
            "map_rel": _rel(m, ref[f"radio_map_{nu}"]),
            "map_pixels_off_1e-6": int(np.sum(np.abs(m - ref[f"radio_map_{nu}"]) > 1e-6 * np.abs(m))),
            "mean_Jy_sr": float(jnp.mean(m)),
        }

    # 3. independent draws on the same halos: statistics against XGPaint's
    del rs
    pos = sub["pos"]
    chi_h = np.linalg.norm(pos, axis=1)
    ra_h, dec_h, _ = eg._radec(pos)
    zh = ref["cib_redshift_cen"]
    t0 = time.perf_counter()
    mine = eg.cib_sources(jax.random.key(7), COSMO, ra_h, dec_h, zh, M, chi=chi_h)
    t_src = time.perf_counter() - t0
    n_sat_x, n_sat_m = ref["cib_m_sat"].size, mine.ra.size - mine.n_cen
    out["cib_n_sat"] = {"xgpaint": int(n_sat_x), "narcissus": int(n_sat_m),
                        "expected": float(ref["cib_n_sat_bar"].sum())}
    host_x = np.repeat(np.arange(M.size), ref["cib_n_sat"])
    mu_x = ref["cib_m_sat"] / M[host_x]
    mu_m = mine.mass[mine.n_cen:] / M[mine.host[mine.n_cen:]]
    xyz = lambda ra, dec, r: r[:, None] * eg._unit(ra, dec)
    r_x = np.linalg.norm(xyz(*_sky(ref["cib_theta_sat"], ref["cib_phi_sat"]).values(), ref["cib_dist_sat"]) - pos[host_x], axis=1)
    hm = mine.host[mine.n_cen:]
    r_m = np.linalg.norm(xyz(mine.ra[mine.n_cen:], mine.dec[mine.n_cen:], mine.chi[mine.n_cen:]) - pos[hm], axis=1)
    R = lambda Mh: (3 * Mh / (4 * math.pi * 2.78e11 * OM * H**2 * 200)) ** (1 / 3)
    qs = [0.1, 0.5, 0.9, 0.99]
    out["cib_mu_quantiles"] = {"xgpaint": np.quantile(mu_x, qs).tolist(), "narcissus": np.quantile(mu_m, qs).tolist()}
    rr_x, rr_m = r_x / R(M[host_x]), r_m / R(M[hm])
    out["cib_r_over_R_quantiles"] = {"xgpaint": np.quantile(rr_x, qs).tolist(), "narcissus": np.quantile(rr_m, qs).tolist()}
    mu_x, mu_m, rr_x, rr_m = mu_x[::10], mu_m[::10], rr_x[::10], rr_m[::10]
    del mine, r_x, r_m, host_x, hm

    # spectra and mean intensities: an ensemble of narcissus draws against XGPaint's single draw.
    # The radio luminosity function is steep at the bright end, so the radio maps keep sources below 5 mJy.
    lmax, n_seeds, cut = 2 * NSIDE_REF, 8, 5e-3
    ell = np.arange(lmax + 1)
    sel = (ell >= 100) & (ell <= 1500)
    band = lambda c: float(np.sum((2 * ell + 1)[sel] * c[sel]))
    f_x = np.concatenate([ref["radio_flux_I_150"], ref["radio_flux_II_150"]])
    x_maps = {f"cib_{nu}": x_units * ref[f"cib_map_{nu}"] for nu in (143, 545)}
    x_maps["radio_150"] = np.asarray(eg.paint_points(NSIDE_REF, rpix, np.where(f_x < cut, f_x, 0.0)))
    x_cl = {k: cl(m, lmax) for k, m in x_maps.items()}
    ens = {k: [] for k in x_maps}
    means = {k: [] for k in x_maps}
    bins = np.logspace(-6, 1, 29)
    counts_m = []
    for seed in range(n_seeds):
        key = jax.random.key(100 + seed)
        mine = eg.cib_sources(key, COSMO, ra_h, dec_h, zh, M, chi=chi_h)
        mpix = eg.point_pixels(NSIDE_REF, mine.ra, mine.dec)
        maps = {f"cib_{nu}": np.asarray(eg.paint_points(NSIDE_REF, mpix, eg.cib_flux(p, mine, nu))) for nu in (143, 545)}
        rmine = eg.radio_sources(key, COSMO, ra_h, dec_h, zh, M, chi=chi_h)
        f_m = np.asarray(eg.radio_flux(rp, rmine, 150))
        counts_m.append(np.histogram(f_m, bins)[0])
        maps["radio_150"] = np.asarray(eg.paint_points(NSIDE_REF, eg.point_pixels(NSIDE_REF, rmine.ra, rmine.dec),
                                                       np.where(f_m < cut, f_m, 0.0)))
        del mine, rmine
        for k, m in maps.items():
            ens[k].append(cl(m, lmax))
            means[k].append(m.mean() / x_maps[k].mean())
    for k in x_maps:
        r = np.array([band(c) / band(x_cl[k]) for c in ens[k]])
        out[f"{k}_cl_ratio_100_1500"] = {"mean": float(r.mean()), "std": float(r.std(ddof=1))}
        out[f"{k}_mean_ratio"] = {"mean": float(np.mean(means[k])), "std": float(np.std(means[k], ddof=1))}
    out["time_cib_sources_s"] = t_src
    out["xgpaint_time_cib_sources_s"] = float(ref["cib_time_sources"])
    np.savez(DATA / "xgpaint_compare.npz", mu_x=mu_x, mu_m=mu_m, rr_x=rr_x, rr_m=rr_m, bins=bins,
             counts_m=np.array(counts_m), counts_x=np.histogram(f_x, bins)[0],
             **{f"cl_{k}_xg": v for k, v in x_cl.items()}, **{f"cl_{k}_mine": np.array(v) for k, v in ens.items()})
    write("xgpaint", out)


def section_fixture():
    """`tests/fixtures/xgpaint_extragalactic.npz`: 32 sources of each kind and XGPaint's fluxes for them,
    from the XGPaint run on the 20000-halo catalog in `$DATA/tiny`. CIB fluxes are in MJy (XGPaint's
    normalisation), radio fluxes in Jy."""
    ref = np.load(DATA / "tiny" / "xgpaint_ref.npz")
    M = np.load(DATA / "tiny" / "halos_sub.npz")["mass"]
    rp = eg.RADIO_PARAMS
    pick = lambda n: np.linspace(0, n - 1, 32).astype(int)
    out = {}
    for kind, mass in (("cen", M), ("sat", ref["cib_m_sat"])):
        i = pick(mass.size)
        out[f"cib_{kind}_mass"] = mass[i]
        for k in ("redshift", "dist"):
            out[f"cib_{kind}_{k}"] = ref[f"cib_{k}_{kind}"][i]
        for nu in FREQS:
            out[f"cib_{kind}_flux_{nu}"] = ref[f"cib_flux_{kind}_{nu}"][i]
    for t in ("I", "II"):
        n = ref[f"radio_nsources_{t}"]
        host = np.repeat(np.arange(n.size), n)
        i = pick(host.size)
        out[f"radio_{t}_redshift"] = ref["radio_redshift"][host[i]]
        out[f"radio_{t}_dist"] = ref["radio_dist"][host[i]]
        out[f"radio_{t}_u"] = _lf_uniform(ref[f"radio_L_{t}_151"][i], rp[t + "_m"], rp[t + "_n"], rp[t + "_L_b"],
                                          rp[t + "_L_min"])
        out[f"radio_{t}_a"] = ref[f"radio_a_coeff_{t}"][i]
        out[f"radio_{t}_cos_view"] = ref[f"radio_costheta_{t}"][i]
        for nu in FREQS:
            out[f"radio_{t}_flux_{nu}"] = ref[f"radio_flux_{t}_{nu}"][i]
    j = np.linspace(0, ref["lf_u"].size - 1, 101).astype(int)
    out.update(lf_u=ref["lf_u"][j], lf_I=ref["lf_I"][j], lf_II=ref["lf_II"][j])
    np.savez(ROOT / "tests" / "fixtures" / "xgpaint_extragalactic.npz", **out)


def section_xgpaint_seeds():
    """Ensemble against ensemble: XGPaint's draws (its reference run plus `xg_seed*.npz` from
    `xgpaint_reference.jl ... <seed>`) against the 8 narcissus draws of `section_xgpaint`."""
    cmp_ = np.load(DATA / "xgpaint_compare.npz")
    x_units = eg.XGPAINT_L0 * 92.0
    lmax = 2 * NSIDE_REF
    ell = np.arange(lmax + 1)
    sel = (ell >= 100) & (ell <= 1500)
    band = lambda c: float(np.sum((2 * ell + 1)[sel] * c[sel]))
    cls_x = {k: [cmp_[f"cl_{k}_xg"]] for k in ("cib_143", "cib_545", "radio_150")}
    for f in sorted(DATA.glob("xg_seed*.npz")):
        d = np.load(f)
        for nu in (143, 545):
            cls_x[f"cib_{nu}"].append(cl(x_units * d[f"cib_map_{nu}"], lmax))
        fl = d["radio_flux_150"]
        pix = eg.point_pixels(NSIDE_REF, **_sky(d["radio_theta"], d["radio_phi"]))
        m = np.bincount(pix, np.where(fl < 5e-3, fl, 0.0), 12 * NSIDE_REF**2) * (12 * NSIDE_REF**2 / (4 * math.pi))
        cls_x["radio_150"].append(cl(m, lmax))
    np.savez(DATA / "xgpaint_seeds_cls.npz", **{k: np.array(v) for k, v in cls_x.items()})
    xg = {k: [band(c) for c in v] for k, v in cls_x.items()}
    out = json.loads((RESULTS / "extragalactic_xgpaint.json").read_text())
    for k, v in xg.items():
        mine = np.array([band(c) for c in cmp_[f"cl_{k}_mine"]])
        v = np.array(v)
        r = mine.mean() / v.mean()
        err = r * math.sqrt(mine.var(ddof=1) / mine.size / mine.mean() ** 2 + v.var(ddof=1) / v.size / v.mean() ** 2)
        out[f"{k}_cl_ratio_100_1500_ensembles"] = {"ratio": r, "err": err, "n_xgpaint": int(v.size),
                                                   "n_narcissus": int(mine.size),
                                                   "xgpaint_scatter": float(v.std(ddof=1) / v.mean())}
    write("xgpaint", out)


NSIDE_WS = 2048
WS_FREQS = (143, 353, 545)
NSIDE_TSZ = 1024


def section_websky():
    """Paint the CIB at 143, 353 and 545 GHz and radio sources at 143 GHz from all Websky halos (nside 2048)."""
    n = n_halos()
    # chunks of about 2.5e6 CIB sources: the most massive halos come first and carry the most satellites
    R = np.array(np.memmap(DATA / "websky" / "halos.pksc", dtype=np.float32, mode="r", offset=12, shape=(n, 10))[::1000, 6])
    lnmu, n_above = eg._shmf_cumulative(eg.JIANG14_SHMF)
    M_s = 4 * math.pi / 3 * RHO_M * R.astype(np.float64) ** 3
    per = 1000 * (1 + np.interp(np.log(eg.JIANG14_SHMF["m_min"] / M_s), lnmu, n_above))
    edges = np.unique(np.concatenate([[0], np.searchsorted(np.cumsum(per), np.arange(2.5e6, per.sum(), 2.5e6)) * 1000, [n]]))
    edges = np.unique(np.concatenate([edges, np.arange(0, n, 1_000_000), [n]]))
    z_of_chi = websky_z_of_chi()
    maps = {f"cib_{nu}": np.zeros(12 * NSIDE_WS**2, np.float32) for nu in WS_FREQS}
    maps["radio_143"] = np.zeros(12 * NSIDE_WS**2, np.float32)
    n_sat = n_radio = 0
    t0 = time.perf_counter()
    for i, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
        pos, M = pksc(int(start), int(stop))
        chi = np.linalg.norm(pos, axis=1)
        z = z_of_chi(chi)
        ra, dec, _ = eg._radec(pos)
        key = jax.random.fold_in(jax.random.key(2026), i)
        src = eg.cib_sources(key, COSMO, ra, dec, z, M, chi=chi)
        pix = eg.point_pixels(NSIDE_WS, src.ra, src.dec)
        for nu in WS_FREQS:
            maps[f"cib_{nu}"] += paint_bucketed(NSIDE_WS, lambda s: eg.cib_flux(eg.CIB_PARAMS, s, nu), src, pix)
        n_sat += src.ra.size - src.n_cen
        if M[0] > eg.RADIO_PARAMS["min_mass"]:
            rs = eg.radio_sources(key, COSMO, ra, dec, z, M, chi=chi)
            rpix = eg.point_pixels(NSIDE_WS, rs.ra, rs.dec)
            maps["radio_143"] += paint_bucketed(NSIDE_WS, lambda s: eg.radio_flux(eg.RADIO_PARAMS, s, 143), rs, rpix)
            n_radio += rs.ra.size
        del src
        print(f"{start + M.size} / {n} halos, {n_sat} satellites, {n_radio} radio sources, "
              f"{time.perf_counter() - t0:.0f} s, {_rss_mb()} MB", flush=True)
    np.savez(DATA / "websky_narcissus_maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()})
    write("websky_paint", {"n_halos": n, "n_satellites": n_sat, "n_radio": n_radio, "L0": eg.CIB_PARAMS["L0"],
                           "time_s": time.perf_counter() - t0, "nside": NSIDE_WS})


def m200m_to_m200c(M200m, z):
    """`M_200c` of NFW halos with Duffy et al. (2008) `c_200c` whose `M_200m` is given (comoving units)."""
    from narcissus.fields import baryonify as bfy

    zg = np.linspace(0.0, 5.0, 101)
    lmc = np.linspace(11.0, 16.5, 221)
    Mc, Z = np.meshgrid(10**lmc, zg, indexing="ij")
    Rc = np.asarray(bfy.r200c(COSMO, jnp.asarray(Mc), jnp.asarray(Z)))
    c = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(Z), H))
    m = lambda x: np.log1p(x) - x / (1 + x)
    rho_s = Mc / (4 * math.pi * (Rc / c) ** 3 * m(c))
    rho_m = OM * 2.775e11 * H**2  # comoving mean density
    # R_200m: mean enclosed density 200 rho_m; solve in x = r / r_s by bisection
    lo, hi = np.full(Mc.shape, 1e-3), np.full(Mc.shape, 1e3)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        dens = 3 * rho_s * m(mid) / mid**3
        big = dens > 200 * rho_m
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    Mm = 4 * math.pi * rho_s * (Rc / c) ** 3 * m(lo)
    iz = np.clip(np.searchsorted(zg, z), 1, zg.size - 1)
    out = np.empty_like(M200m)
    for k in np.unique(iz):
        s = iz == k
        w = (z[s] - zg[k - 1]) / (zg[k] - zg[k - 1])
        f = lambda j: np.interp(np.log10(M200m[s]), np.log10(Mm[:, j]), lmc)
        out[s] = 10 ** ((1 - w) * f(k - 1) + w * f(k))
    return out


def halo_table_by_z(zg, Mg, cg, proj_cutoff=20.0):
    """`baryonify.halo_table` of the S19 model, one redshift node at a time (the whole grid at once exceeds 4 GB)."""
    from narcissus.fields import baryonify as bfy

    tabs = [bfy.halo_table(bfy.S19_PARAMS, COSMO, jnp.asarray([z]), jnp.asarray(Mg), jnp.asarray(cg),
                           proj_cutoff=proj_cutoff) for z in zg]
    t = tabs[0]
    return dataclasses.replace(t, z=jnp.asarray(zg), displacement=jnp.concatenate([x.displacement for x in tabs]),
                               y=jnp.concatenate([x.y for x in tabs]), tau=jnp.concatenate([x.tau for x in tabs]))


def section_tsz():
    """Compton-y of the Schneider et al. (2019) gas (`baryonify.paint_shell`) on Websky halos, against Websky's y."""
    from narcissus.fields import baryonify as bfy

    m_min = 1.3e13  # M_200m
    n = n_halos()
    R = np.array(np.memmap(DATA / "websky" / "halos.pksc", dtype=np.float32, mode="r", offset=12, shape=(n, 10))[::1000, 6])
    n_use = int(np.searchsorted(-(4 * math.pi / 3 * RHO_M * R.astype(float) ** 3), -m_min)) * 1000
    z_of_chi = websky_z_of_chi()
    zg = np.expm1(np.linspace(0.0, math.log(5.6), 14))
    Mg = np.geomspace(5e12, 5e15, 16)
    cg = np.array([1.5, 2.5, 3.5, 4.5, 6.0])
    t0 = time.perf_counter()
    table = halo_table_by_z(zg, Mg, cg)
    t_table = time.perf_counter() - t0
    ymap = np.zeros(12 * NSIDE_TSZ**2)
    print(f"table: {t_table:.0f} s, {_rss_mb()} MB", flush=True)
    pix_area = 4 * math.pi / (12 * NSIDE_TSZ**2)
    n_pairs = 0
    for start in range(0, n_use, 1_000_000):
        pos, Mm = pksc(start, min(start + 1_000_000, n_use))
        chi = np.linalg.norm(pos, axis=1)
        z = z_of_chi(chi)
        Mc = m200m_to_m200c(Mm, z)
        c = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(z), H))
        ra, dec, _ = eg._radec(pos)
        # blocks of at most 1e7 halo-pixel pairs (each disc reaches 5 R_200c) and 1e5 halos (`paint_shell`
        # interpolates a 1024-point profile per halo)
        theta5 = 5 * np.asarray(bfy.r200c(COSMO, jnp.asarray(Mc), jnp.asarray(z))) / chi
        cum = np.cumsum(math.pi * theta5**2 / pix_area + 1)
        cuts = np.searchsorted(cum, np.arange(1e7, cum[-1], 1e7))
        cuts = np.unique(np.concatenate([[0], cuts, np.arange(0, Mc.size, 100_000), [Mc.size]]))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            sl = slice(lo, hi)
            pairs = bfy.halo_pairs(COSMO, NSIDE_TSZ, ra[sl], dec[sl], z[sl], Mc[sl], epsilon_max=5.0, min_pixels=0)
            ymap += np.asarray(bfy.paint_shell(pairs, table, jnp.asarray(z[sl]), jnp.asarray(Mc[sl]), jnp.asarray(c[sl]),
                                               field="y"))
            del pairs
            jax.clear_caches()  # every block has its own array sizes; cached executables would pile up
        n_pairs += int(cum[-1])
        print(f"{start + Mm.size} / {n_use} halos, ~{n_pairs:.2e} pairs, {time.perf_counter() - t0:.0f} s, {_rss_mb()} MB",
              flush=True)
    np.save(DATA / "websky_narcissus_y.npy", ymap.astype(np.float32))
    write("tsz_paint", {"n_halos": n_use, "m200m_min": m_min, "time_table_s": t_table,
                        "time_s": time.perf_counter() - t0, "nside": NSIDE_TSZ, "epsilon_max": 5.0, "proj_cutoff": 20.0})


def section_grad():
    """Reverse-mode gradients of a weighted sum of the painted maps against central finite differences."""
    sub = np.load(DATA / "halos_sub.npz")
    pos, M = sub["pos"][::20], sub["mass"][::20]
    chi = np.linalg.norm(pos, axis=1)
    z = websky_z_of_chi()(chi)
    ra, dec, _ = eg._radec(pos)
    nside = 256
    key = jax.random.key(3)
    cib = eg.cib_sources(key, COSMO, ra, dec, z, M, chi=chi)
    rad = eg.radio_sources(key, COSMO, ra, dec, z, M, chi=chi)
    w = jax.random.normal(jax.random.key(4), (12 * nside**2,))
    cpix, rpix = eg.point_pixels(nside, cib.ra, cib.dec), eg.point_pixels(nside, rad.ra, rad.dec)

    def loss_cib(q):
        T = eg.intensity_to_temperature(eg.paint_points(nside, cpix, eg.cib_flux(q, cib, 150.0)), 150.0)
        return jnp.sum(w * T) * 1e6

    def loss_radio(q):
        T = eg.intensity_to_temperature(eg.paint_points(nside, rpix, eg.radio_flux(q, rad, 150.0)), 150.0)
        return jnp.sum(w * T) * 1e6

    out = {"n_cib_sources": int(cib.ra.size), "n_radio_sources": int(rad.ra.size)}
    for name, loss, params, keys in (
        ("cib", loss_cib, eg.CIB_PARAMS, ["T0", "alpha", "beta", "eta", "log10_M_eff", "sigma2_LM"]),
        ("radio", loss_radio, eg.RADIO_PARAMS, ["I_R_int", "I_gamma", "I_L_b", "I_m", "II_m", "II_n", "II_L_min"]),
    ):
        q0 = {k: jnp.asarray(float(v)) for k, v in params.items()}
        g = jax.grad(loss)(q0)
        for k in keys:
            h = 1e-5 * max(abs(float(q0[k])), 1e-3)
            fd = (loss({**q0, k: q0[k] + h}) - loss({**q0, k: q0[k] - h})) / (2 * h)
            out[f"{name}_{k}"] = {"grad": float(g[k]), "fd": float(fd), "rel": float(abs(g[k] - fd) / abs(fd))}
    write("grad", out)


def degrade(path, nside_out):
    """Average a RING HEALPix FITS map to `nside_out` in chunks, without loading it whole."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as f:
        col = f[1].data["PIXELS"] if "PIXELS" in f[1].columns.names else f[1].data.field(0)
        npix = col.size
        nside_in = int(math.isqrt(npix // 12))
        base_in = ducc0.healpix.Healpix_Base(nside_in, "RING")
        base_out = ducc0.healpix.Healpix_Base(nside_out, "RING")
        out = np.zeros(12 * nside_out**2)
        for lo in range(0, npix, 1 << 24):
            idx = np.arange(lo, min(lo + (1 << 24), npix))
            parent = base_out.vec2pix(base_in.pix2vec(idx))
            out += np.bincount(parent, np.asarray(col[lo : lo + idx.size], np.float64), minlength=out.size)
    return out * (12 * nside_out**2) / npix


def section_websky_cl():
    """Spectra and mean intensities of the narcissus full-sky maps against Websky's."""
    ws = DATA / "websky"
    mine = np.load(DATA / "websky_narcissus_maps.npz")
    lmax = 3 * NSIDE_WS - 1
    out, cls = {}, {}
    pairs = {f"cib_{nu}": (ws / f"cib_{nu}.fits", 1e6) for nu in WS_FREQS}  # Websky CIB maps are in MJy/sr
    pairs["radio_143"] = (ws / "map_healpix_4096_f143.fits", 1.0)
    paint = json.loads((RESULTS / "extragalactic_websky_paint.json").read_text())
    pix_sr = 4 * math.pi / (12 * NSIDE_WS**2)
    ell = np.arange(lmax + 1)

    def compare(k, m, theirs):
        cls[k] = (cl(m, lmax), cl(theirs, lmax))
        out[k] = {"mean_narcissus_Jy_sr": float(m.mean()), "mean_websky_Jy_sr": float(theirs.mean()),
                  "mean_ratio": float(m.mean() / theirs.mean())}
        for lo, hi in ((100, 500), (500, 1500), (1500, 3000), (3000, 6000)):
            sel = (ell >= lo) & (ell < hi)
            out[k][f"cl_ratio_{lo}_{hi}"] = float(np.sum((2 * ell + 1)[sel] * cls[k][0][sel]) / np.sum((2 * ell + 1)[sel] * cls[k][1][sel]))

    for k, (path, unit) in pairs.items():
        theirs = degrade(path, NSIDE_WS) * unit
        m = np.asarray(mine[k], np.float64)
        if k.startswith("cib"):
            m *= eg.CIB_PARAMS["L0"] / paint["L0"]  # the normalisation the maps were painted with
        compare(k, m, theirs)
        if k.startswith("radio"):
            # the brightest few sources dominate the radio spectrum: zero pixels holding more than S_cut
            for s_cut in (0.1, 0.005):
                compare(f"{k}_below_{s_cut * 1e3:g}mJy", np.where(m * pix_sr < s_cut, m, 0.0),
                        np.where(theirs * pix_sr < s_cut, theirs, 0.0))
        del theirs
    if (DATA / "websky_narcissus_y.npy").exists():
        y = np.load(DATA / "websky_narcissus_y.npy").astype(np.float64)
        theirs = degrade(ws / "tsz_2048.fits", NSIDE_TSZ)
        lmax_y = 3 * NSIDE_TSZ - 1
        cls["tsz"] = (cl(y, lmax_y), cl(theirs, lmax_y))
        out["tsz"] = {"mean_narcissus": float(y.mean()), "mean_websky": float(theirs.mean())}
        ell = np.arange(lmax_y + 1)
        for lo, hi in ((100, 500), (500, 1500), (1500, 3000)):
            sel = (ell >= lo) & (ell < hi)
            out["tsz"][f"cl_ratio_{lo}_{hi}"] = float(np.sum((2 * ell + 1)[sel] * cls["tsz"][0][sel]) / np.sum((2 * ell + 1)[sel] * cls["tsz"][1][sel]))
        tcmb2 = (1e6 * float(eg.y_to_temperature(1.0, 150.0))) ** 2
        L = 2000
        out["tsz"]["D2000_150GHz_uK2"] = {w: float(L * (L + 1) / (2 * math.pi) * np.mean(c[L - 50 : L + 51]) * tcmb2)
                                          for w, c in zip(("narcissus", "websky"), cls["tsz"])}
    np.savez(DATA / "websky_cls.npz", **{f"{k}_{w}": c for k, v in cls.items() for w, c in zip(("narcissus", "websky"), v)})
    write("websky", out)


def _binned(ell, c, edges):
    return np.array([np.mean(c[(ell >= a) & (ell < b)]) for a, b in zip(edges[:-1], edges[1:])])


def section_plot():
    """`docs/figures/extragalactic_validation.png` from the `xgpaint` and `websky_cl` outputs."""
    import matplotlib.pyplot as plt

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    xg = np.load(DATA / "xgpaint_compare.npz")
    ws = np.load(DATA / "websky_cls.npz")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

    xs = np.load(DATA / "xgpaint_seeds_cls.npz")
    edges = np.geomspace(30, 2 * NSIDE_REF, 16).astype(int)
    lc = np.sqrt(edges[:-1] * edges[1:])
    for k, lab in (("cib_143", "CIB 143 GHz"), ("cib_545", "CIB 545 GHz"), ("radio_150", "radio 150 GHz, $S<5$ mJy")):
        ell = np.arange(xg[f"cl_{k}_xg"].size)
        x = np.array([_binned(ell, c, edges) for c in xs[k]])
        m = np.array([_binned(ell, c, edges) for c in xg[f"cl_{k}_mine"]])
        r = m.mean(0) / x.mean(0)
        e = r * np.sqrt(m.var(0, ddof=1) / len(m) / m.mean(0) ** 2 + x.var(0, ddof=1) / len(x) / x.mean(0) ** 2)
        ax[0].errorbar(lc, r, e, label=lab, capsize=0, marker=".")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set(xscale="log", xlabel=r"$\ell$", ylabel=r"$\langle C_\ell^{\rm narcissus}\rangle / \langle C_\ell^{\rm XGPaint}\rangle$",
              title="Same halos as XGPaint.jl (8 and 4 draws)", ylim=(0.8, 1.2))
    ax[0].legend(fontsize=8)

    s = np.sqrt(xg["bins"][:-1] * xg["bins"][1:])
    dS = np.diff(xg["bins"])
    ax[1].loglog(s, xg["counts_x"] / dS * s**2.5, "k-", label="XGPaint.jl")
    ax[1].errorbar(s, xg["counts_m"].mean(0) / dS * s**2.5, xg["counts_m"].std(0) / dS * s**2.5, fmt=".",
                   label="narcissus (8 draws)")
    ax[1].set(xlabel="$S_{150}$ [Jy]", ylabel=r"$S^{2.5}\,dN/dS$ (1/400 of the Websky halos)",
              title="Radio source counts, 150 GHz")
    ax[1].legend(fontsize=8)

    lmax = 3 * NSIDE_WS - 1
    ell = np.arange(lmax + 1)
    edges = np.geomspace(30, lmax, 25).astype(int)
    for k, lab in (("cib_143", "CIB 143 GHz"), ("cib_353", "CIB 353 GHz"), ("cib_545", "CIB 545 GHz"),
                   ("radio_143_below_5mJy", "radio 143 GHz, $S<5$ mJy"), ("tsz", "tSZ (S19 gas; Websky: B12)")):
        n = ws[f"{k}_narcissus"].size
        e = edges[edges < n]
        a, b = (_binned(ell[:n], ws[f"{k}_{w}"], e) for w in ("narcissus", "websky"))
        ax[2].plot(np.sqrt(e[:-1] * e[1:]), a / b, label=lab, marker=".")
    ax[2].axhline(1, color="k", lw=0.6)
    ax[2].set(xscale="log", yscale="log", xlabel=r"$\ell$", ylabel=r"$C_\ell^{\rm narcissus} / C_\ell^{\rm Websky}$",
              title="Full Websky catalog (nside 2048; tSZ 1024)", ylim=(0.1, 2))
    ax[2].set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax[2].minorticks_off()
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "extragalactic_validation.png", dpi=150)


if __name__ == "__main__":
    globals()[f"section_{sys.argv[1]}"]()
