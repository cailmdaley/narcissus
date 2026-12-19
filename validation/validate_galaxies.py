"""Validation of narcissus.galaxies.clustering against theory, analytic results and GLASS.

Sections (run one with `--section`, or all):

clustering
    Correlated lognormal shells (`nside = 256`, band limit `lmax = 512`) sampled
    three ways on the same band-limited field: narcissus with positions uniform
    in pixels, narcissus with exact positions (`delta_alm`), and
    `glass.positions_from_delta`. Galaxy harmonic coefficients are measured from
    the exact point positions (`ducc0.sht.adjoint_synthesis_general`, no
    pixelisation), so the transfer of each sampler relative to the input field
    is measured directly. Also: redshift draws against the exact `n(z)` and
    GLASS, and the cross-spectrum of two tracer populations on the same shells.
bias
    Second-order local and tidal bias on Gaussian shells, and log-linear bias on
    lognormal shells, against their exact correlation-function predictions.
hod
    Halo-occupation draw on an unclustered and a clustered field against the
    angular halo model (one-halo term and large-scale bias).
rsd
    Redshift-space distortions from `shell_velocities` against CAMB number
    counts with and without the redshift-space term.
magnification
    Magnification bias from deflected positions and magnified fluxes with a
    flux cut, against the counts-level response `2 (alpha - 1) kappa`.

Writes `validation/results/galaxies_<section>.json` and `docs/figures/galaxies_<section>.png`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path

import ducc0
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
COSMO = theory.Cosmology(sigma_8=0.811, A_s=None)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def point_alm(ra, dec, lmax, weights=None):
    """Overdensity harmonic coefficients of a point set, `sum_g Y*_lm(n_g) / nbar` (monopole removed)."""
    loc = np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))])
    w = np.ones((1, ra.size)) if weights is None else np.asarray(weights, dtype=np.float64)[None]
    alm = ducc0.sht.adjoint_synthesis_general(
        lmax=lmax, map=w, loc=loc, spin=0, epsilon=1e-7, nthreads=NTHREADS
    )[0]
    nbar = np.sum(w) / (4.0 * math.pi)
    alm = alm / nbar
    alm[0] = 0.0
    return alm


def cl(a, b=None):
    return hp.alm2cl(a, a if b is None else b)


def band(x, ell, lo, hi):
    m = (ell >= lo) & (ell <= hi)
    return float(np.mean(x[..., m]))


def binned(x, edges):
    ell = np.arange(x.shape[-1])
    return np.array([np.mean(x[..., (ell >= lo) & (ell < hi)], axis=-1) for lo, hi in zip(edges[:-1], edges[1:])]).T


def lognormal_skies(shells, nside, lmax, n_skies, seed, *, cls=None, ncorr=3):
    """Yield `(delta_alm, d_band)`: band-limited lognormal shells and their HEALPix maps."""
    if cls is None:
        cls = np.asarray(theory.shell_cls(COSMO, shells, lmax=lmax), dtype=np.float64)
    n_lat = 2 * sht.nalm(lmax) - (lmax + 1)
    for i in range(n_skies):
        latents = jax.random.normal(jax.random.key(seed + i), (len(shells), n_lat))
        maps = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=ncorr, nthreads=NTHREADS)
        alm = np.stack([np.asarray(sht.map2alm(m, lmax, niter=3, nthreads=NTHREADS)) for m in maps])
        d_band = np.stack([np.asarray(sht.alm2map(jnp.asarray(a), nside, lmax=lmax, nthreads=NTHREADS)) for a in alm])
        yield alm, d_band


def write(name, results):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"galaxies_{name}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# clustering
# ---------------------------------------------------------------------------


def section_clustering():
    import glass

    nside, lmax, n_skies = 256, 512, 10
    zb = theory.distance_grid(COSMO, 0.0, 1.5, num=7)
    shells = theory.linear_windows(zb)
    n_shells = len(shells)
    z_grid = np.linspace(0.0, 1.6, 800)
    nz = (z_grid / 0.45) ** 2 * np.exp(-((z_grid / 0.45) ** 1.5))
    bz = lambda z: 1.0 + 0.8 * z
    ngal = 0.3  # arcmin^-2 over all shells
    b_s = np.asarray(clustering.shell_average(bz, shells, z_grid, nz))
    nbar_s = np.asarray(clustering._shell_densities(shells, z_grid, nz, ngal))
    # second tracer: narrower n(z), different bias
    nz_b = np.exp(-0.5 * ((z_grid - 0.7) / 0.15) ** 2)
    bz_b = lambda z: 2.0 + 0.0 * z
    b_s_b = np.asarray(clustering.shell_average(bz_b, shells, z_grid, nz_b))

    methods = ("uniform", "exact", "glass")
    ell = np.arange(lmax + 1)
    cross = {m: np.zeros((n_skies, n_shells, lmax + 1)) for m in methods}
    auto = {m: np.zeros((n_skies, n_shells, lmax + 1)) for m in methods}
    field = np.zeros((n_skies, n_shells, lmax + 1))
    xtracer = np.zeros((n_skies, n_shells, lmax + 1))
    timing = {m: [] for m in methods}
    overflow = []
    for k, (alm, d_band) in enumerate(lognormal_skies(shells, nside, lmax, n_skies, 100)):
        field[k] = np.array([cl(a) for a in alm])
        key = jax.random.key(1000 + k)
        t0 = time.perf_counter()
        cat_u = clustering.sample_galaxies(d_band, shells, z_grid, nz, ngal, key, bias=bz, nthreads=NTHREADS)
        timing["uniform"].append(time.perf_counter() - t0)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            cat_e = clustering.sample_galaxies(
                d_band, shells, z_grid, nz, ngal, key, bias=bz, delta_alm=alm, nthreads=NTHREADS
            )
            timing["exact"].append(time.perf_counter() - t0)
        overflow.append([str(w.message) for w in rec])
        rng = np.random.default_rng(2000 + k)
        t0 = time.perf_counter()
        glass_pos = []
        for s in range(n_shells):
            parts = [np.column_stack([lon, lat]) for lon, lat, _ in glass.positions_from_delta(
                float(nbar_s[s]), d_band[s], bias=float(b_s[s]), bias_model=glass.linear_bias, rng=rng
            )]
            glass_pos.append(np.concatenate(parts))
        timing["glass"].append(time.perf_counter() - t0)
        cat_b = clustering.sample_galaxies(
            d_band, shells, z_grid, nz_b, 0.1, jax.random.key(3000 + k), bias=bz_b, delta_alm=alm, nthreads=NTHREADS
        )
        for s in range(n_shells):
            sel_u = cat_u.shell == s
            sel_e = cat_e.shell == s
            g = {
                "uniform": point_alm(cat_u.ra[sel_u], cat_u.dec[sel_u], lmax),
                "exact": point_alm(cat_e.ra[sel_e], cat_e.dec[sel_e], lmax),
                "glass": point_alm(glass_pos[s][:, 0], glass_pos[s][:, 1], lmax),
            }
            counts = {"uniform": sel_u.sum(), "exact": sel_e.sum(), "glass": glass_pos[s].shape[0]}
            for m in methods:
                cross[m][k, s] = cl(g[m], alm[s])
                auto[m][k, s] = cl(g[m]) - 4.0 * math.pi / counts[m]
            sel_b = cat_b.shell == s
            xtracer[k, s] = cl(g["exact"], point_alm(cat_b.ra[sel_b], cat_b.dec[sel_b], lmax))
        print(f"sky {k}: N = {cat_u.size}, {cat_e.size}, times {[round(timing[m][-1], 2) for m in methods]}", flush=True)

    pw = hp.pixwin(nside, lmax=lmax)
    f_mean = field.mean(0)
    summary = {}
    for m in methods:
        t_cross = cross[m].mean(0) / (b_s[:, None] * f_mean)
        t_auto = auto[m].mean(0) / (b_s[:, None] ** 2 * f_mean)
        se_cross = cross[m].std(0, ddof=1) / np.sqrt(n_skies) / (b_s[:, None] * f_mean)
        summary[m] = {
            "cross_over_b_field_ell_20_100": [band(t, ell, 20, 100) for t in t_cross],
            "cross_over_b_field_ell_400_512": [band(t, ell, 400, 512) for t in t_cross],
            "cross_over_b_field_ell_400_512_se": [band(t, ell, 400, 512) / np.sqrt(113) for t in se_cross],
            "auto_over_b2_field_ell_20_100": [band(t, ell, 20, 100) for t in t_auto],
            "auto_over_b2_field_ell_400_512": [band(t, ell, 400, 512) for t in t_auto],
            "seconds_per_sky": float(np.median(timing[m])),
        }
    xt = xtracer.mean(0) / (b_s[:, None] * b_s_b[:, None] * f_mean)
    summary["two_tracers_cross_over_bA_bB_field_ell_20_400"] = [band(t, ell, 20, 400) for t in xt]
    summary["pixel_window_ell_400_512"] = band(pw, ell, 400, 512)
    summary["envelope_overflow_warnings"] = overflow

    # redshifts: exact target vs narcissus vs GLASS
    zeros = np.zeros((n_shells, 12 * nside**2))
    cat_nz = clustering.sample_galaxies(zeros, shells, z_grid, nz, 0.04, jax.random.key(777), nthreads=NTHREADS)
    w_sum = sum(np.interp(z_grid, np.asarray(sh.za), np.asarray(sh.wa), left=0.0, right=0.0) for sh in shells)
    target = nz * w_sum
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (target[:-1] + target[1:]) * np.diff(z_grid))])
    cdf /= cdf[-1]
    rng = np.random.default_rng(778)
    z_glass = np.concatenate([
        np.asarray(glass.redshifts_from_nz(int(cat_nz.shell_counts[s]), *glass.restrict(z_grid, nz, glass.RadialWindow(np.asarray(sh.za), np.asarray(sh.wa), float(sh.zeff))), rng=rng, warn=False))
        for s, sh in enumerate(shells)
    ])
    summary["redshifts"] = {
        "n": int(cat_nz.size),
        "ks_p_narcissus_vs_exact": float(stats.kstest(cat_nz.z, lambda x: np.interp(x, z_grid, cdf)).pvalue),
        "ks_p_glass_vs_exact": float(stats.kstest(z_glass, lambda x: np.interp(x, z_grid, cdf)).pvalue),
        "mean_exact": float(np.trapezoid(z_grid * target, z_grid) / np.trapezoid(target, z_grid)),
        "mean_narcissus": float(np.mean(cat_nz.z)),
        "mean_glass": float(np.mean(z_glass)),
    }
    summary["config"] = dict(nside=nside, lmax=lmax, n_skies=n_skies, n_shells=n_shells, ngal=ngal, nthreads=NTHREADS)
    write("clustering", summary)
    np.savez(
        RESULTS / "galaxies_clustering.npz",
        **{f"cross_{m}": cross[m].mean(0) for m in methods},
        **{f"cross_se_{m}": cross[m].std(0, ddof=1) / np.sqrt(n_skies) for m in methods},
        **{f"auto_{m}": auto[m].mean(0) for m in methods},
        field=f_mean,
        b_s=b_s,
        b_s_b=b_s_b,
        xtracer=xtracer.mean(0),
        pixwin=pw,
    )
    plot_clustering()


def plot_clustering():
    d = np.load(RESULTS / "galaxies_clustering.npz")
    ell = np.arange(d["field"].shape[-1])
    edges = np.unique(np.round(np.geomspace(8, ell[-1] + 1, 22)).astype(int))
    centres = 0.5 * (edges[1:] + edges[:-1])
    s = 3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    labels = {"uniform": "narcissus, uniform in pixel", "exact": "narcissus, exact positions", "glass": "GLASS"}
    for i, m in enumerate(("exact", "uniform", "glass")):
        t = binned(d[f"cross_{m}"][s] / (d["b_s"][s] * d["field"][s]), edges)
        ax.plot(centres, t, "o-" if m != "glass" else "s--", ms=4, label=labels[m], color=f"C{i}")
    ax.plot(ell[8:], d["pixwin"][8:], color="0.5", lw=1, label="HEALPix pixel window")
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{g\delta} / (b\,C_\ell^{\delta\delta})$")
    ax.set_xlim(7, 560)
    ax.set_title("transfer of the matter field to galaxy positions")
    ax.legend(fontsize=8)
    ax = axes[1]
    for i, m in enumerate(("exact", "uniform", "glass")):
        t = binned(d[f"auto_{m}"][s] / (d["b_s"][s] ** 2 * d["field"][s]), edges)
        ax.plot(centres, t, "o-" if m != "glass" else "s--", ms=4, label=labels[m], color=f"C{i}")
    ax.plot(ell[8:], d["pixwin"][8:] ** 2, color="0.5", lw=1, label="pixel window squared")
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$(C_\ell^{gg} - 1/\bar n) / (b^2 C_\ell^{\delta\delta})$")
    ax.set_xlim(7, 560)
    ax.set_title("galaxy auto-spectrum")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "galaxies_clustering.png", dpi=150)


# ---------------------------------------------------------------------------
# bias
# ---------------------------------------------------------------------------


def wigner_d(lmax, m1, m2, x):
    """Wigner small-d `d^l_{m1 m2}(arccos x)` for `l = 0..lmax` by the three-term recursion, shape `(lmax + 1, N)`."""
    out = np.zeros((lmax + 1, x.size))
    l0 = max(abs(m1), abs(m2))
    if (m1, m2) == (0, 0):
        start = np.ones_like(x)
    elif (m1, m2) == (2, 2):
        start = ((1 + x) / 2) ** 2
    elif (m1, m2) == (2, -2):
        start = ((1 - x) / 2) ** 2
    elif (m1, m2) == (2, 0):
        start = math.sqrt(3.0 / 8.0) * (1 - x * x)
    else:
        raise ValueError((m1, m2))
    out[l0] = start
    prev = np.zeros_like(x)
    for l in range(l0, lmax):
        a = (2 * l + 1) * (l * (l + 1) * x - m1 * m2)
        b = (l + 1) * math.sqrt(max((l * l - m1 * m1) * (l * l - m2 * m2), 0))
        c = l * math.sqrt(((l + 1) ** 2 - m1 * m1) * ((l + 1) ** 2 - m2 * m2))
        if l == 0:
            nxt = x * out[0]
        else:
            nxt = (a * out[l] - b * prev) / c
        prev = out[l]
        out[l + 1] = nxt
    return out


class Quadrature:
    """Gauss-Legendre quadrature for correlation functions and their spectra on the sphere."""

    def __init__(self, lmax_in, lmax_out, n=None):
        n = n or (2 * lmax_in + lmax_out) // 2 + 4
        self.x, self.w = np.polynomial.legendre.leggauss(n)
        self.lmax_in, self.lmax_out = lmax_in, lmax_out
        self.p = wigner_d(max(lmax_in, lmax_out), 0, 0, self.x)

    def xi(self, cl, m1=0, m2=0):
        d = self.p if (m1, m2) == (0, 0) else wigner_d(self.lmax_in, m1, m2, self.x)
        ell = np.arange(cl.size)
        return ((2 * ell + 1) / (4 * math.pi) * cl) @ d[: cl.size]

    def cl(self, xi):
        return 2 * math.pi * (self.p[: self.lmax_out + 1] * self.w) @ xi


def section_bias():
    nside, lmax, n_field, n_gal = 512, 768, 24, 6
    ell = np.arange(lmax + 1)
    lmeas = 600
    lm = np.arange(lmeas + 1)
    shells = theory.linear_windows(theory.distance_grid(COSMO, 0.3, 0.7, num=2))
    c_mat = np.asarray(theory.shell_cls(COSMO, shells, lmax=lmax), dtype=np.float64)[0, 0]
    c_g = c_mat * np.exp(-((ell / 150.0) ** 2))
    c_g *= 0.3**2 / np.sum((2 * ell + 1) / (4 * math.pi) * c_g)  # Gaussian field with rms 0.3
    quad = Quadrature(lmax, lmeas)
    f_l = np.asarray(lensing.kappa_to_shear_factor(lmax))
    xi = quad.xi(c_g)
    xi_pm = quad.xi(f_l**2 * c_g, 2, 2) ** 2 + quad.xi(f_l**2 * c_g, 2, -2) ** 2
    xi_x2 = quad.xi(f_l * c_g, 2, 0) ** 2
    b1 = 1.4
    configs = {"b2": (1.0, 0.0), "bs2": (0.0, -1.5), "b2+bs2": (1.0, -1.5)}

    def predict(b2, bs2):
        return quad.cl(b1**2 * xi + 0.5 * b2**2 * xi**2 + bs2**2 / 16.0 * xi_pm + 0.5 * b2 * bs2 * xi_x2)

    theory_q = {k: predict(*v) for k, v in configs.items()}
    linear = b1**2 * c_g[: lmeas + 1]
    b_ll = 1.8
    cl_ll_theory = quad.cl(np.expm1(b_ll**2 * xi))
    z_grid = np.linspace(0.2, 0.8, 200)
    nz = np.ones_like(z_grid)
    l_idx, m_idx = sht.alm_ell_m(lmax)
    field = {k: np.zeros((n_field, lmeas + 1)) for k in configs}
    gal_q = np.zeros((n_gal, lmeas + 1))
    gal_ll = np.zeros((n_gal, lmeas + 1))
    for r in range(n_field):
        rng = np.random.default_rng(50 + r)
        re, im = rng.standard_normal((2, sht.nalm(lmax)))
        alm = np.sqrt(c_g[l_idx] / 2.0) * (re + 1j * im)
        alm[m_idx == 0] = np.sqrt(c_g[l_idx[m_idx == 0]]) * re[m_idx == 0]
        g = np.asarray(sht.alm2map(jnp.asarray(alm), nside, lmax=lmax, nthreads=NTHREADS))
        s2 = np.asarray(clustering.tidal_field(jnp.asarray(alm), nside, nthreads=NTHREADS))
        for k, (b2, bs2) in configs.items():
            field[k][r] = hp.anafast(clustering.quadratic_bias(g, b1, b2, bs2, s2=s2), lmax=lmeas, iter=3)
        if r >= n_gal:
            continue
        cat = clustering.sample_galaxies(
            g[None], shells, z_grid, nz, 1.0, jax.random.key(r), bias=(b1, *configs["b2+bs2"]),
            bias_model="quadratic", tidal=s2[None], nthreads=NTHREADS,
        )
        counts = np.bincount(hp.ang2pix(nside, cat.ra, cat.dec, lonlat=True), minlength=g.size)
        gal_q[r] = hp.anafast(counts / counts.mean() - 1.0, lmax=lmeas, iter=3) - 4 * math.pi / cat.size
        d_ln = np.expm1(g - 0.5 * 0.3**2)  # lognormal field from the same Gaussian
        cat = clustering.sample_galaxies(
            d_ln[None], shells, z_grid, nz, 1.0, jax.random.key(100 + r), bias=b_ll,
            bias_model="loglinear", nthreads=NTHREADS,
        )
        counts = np.bincount(hp.ang2pix(nside, cat.ra, cat.dec, lonlat=True), minlength=g.size)
        gal_ll[r] = hp.anafast(counts / counts.mean() - 1.0, lmax=lmeas, iter=3) - 4 * math.pi / cat.size
        print("realisation", r, flush=True)
    bands = ((10, 100), (100, 300), (300, 600))
    res = {"config": dict(nside=nside, lmax_field=lmax, n_field=n_field, n_galaxies=n_gal, b1=b1, configs=configs,
                          b_loglinear=b_ll, sigma_gaussian=0.3, ngal_arcmin2=1.0)}
    for k in configs:
        res[f"field_{k}"] = {
            f"ell_{lo}_{hi}": dict(
                measured_over_theory=band(field[k].mean(0) / theory_q[k], lm, lo, hi),
                se=band(field[k].std(0, ddof=1) / np.sqrt(n_field) / theory_q[k], lm, lo, hi) / np.sqrt(hi - lo),
                nonlinear_fraction=band(1 - linear / theory_q[k], lm, lo, hi),
            )
            for lo, hi in bands
        }
    for name, meas, th in (("galaxies_b2+bs2", gal_q, theory_q["b2+bs2"]), ("galaxies_loglinear", gal_ll, cl_ll_theory)):
        res[name] = {
            f"ell_{lo}_{hi}": dict(
                measured_over_theory=band(meas.mean(0) / th, lm, lo, hi),
                se=band(meas.std(0, ddof=1) / np.sqrt(n_gal) / th, lm, lo, hi) / np.sqrt(hi - lo),
            )
            for lo, hi in bands
        }
    res["loglinear_theory_over_b2C_ell_300_600"] = band(cl_ll_theory / (b_ll**2 * quad.cl(xi)), lm, 300, 600)
    write("bias", res)
    np.savez(RESULTS / "galaxies_bias.npz", gal_q=gal_q.mean(0), gal_q_se=gal_q.std(0, ddof=1) / np.sqrt(n_gal),
             gal_ll=gal_ll.mean(0), gal_ll_se=gal_ll.std(0, ddof=1) / np.sqrt(n_gal), cl_ll=cl_ll_theory,
             cl_lin_ll=b_ll**2 * quad.cl(xi), linear=linear,
             **{f"theory_{k}": v for k, v in theory_q.items()}, **{f"field_{k}": v.mean(0) for k, v in field.items()},
             **{f"field_se_{k}": v.std(0, ddof=1) / np.sqrt(n_field) for k, v in field.items()})
    plot_bias()


def plot_bias():
    d = np.load(RESULTS / "galaxies_bias.npz")
    lm = np.arange(d["linear"].size)
    edges = np.unique(np.round(np.geomspace(4, lm[-1] + 1, 24)).astype(int))
    c = 0.5 * (edges[1:] + edges[:-1])
    w = np.sqrt(np.diff(edges))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    pref = lm * (lm + 1) / (2 * math.pi)
    ax.plot(lm, pref * d["linear"], color="0.5", ls="--", lw=1, label=r"linear term $b_1^2 C_\ell$")
    for i, (k, lab) in enumerate((("b2", r"$b_2 = 1$"), ("bs2", r"$b_{s^2} = -1.5$"), ("b2+bs2", "both"))):
        ax.plot(lm, pref * d[f"theory_{k}"], color=f"C{i}", lw=1.2, label=f"exact prediction, {lab}")
        ax.errorbar(c, binned(pref * d[f"field_{k}"], edges), yerr=binned(pref * d[f"field_se_{k}"], edges) / w, fmt="o", ms=3, color=f"C{i}")
    g = c < 300  # above, the quadratic galaxy spectrum is below 1% of the shot noise
    ax.errorbar(c[g] * 1.04, binned(pref * d["gal_q"], edges)[g], yerr=(binned(pref * d["gal_q_se"], edges) / w)[g], fmt="s", ms=4, mfc="none", color="C2", label="galaxies, both (shot noise subtracted)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"multipole $\ell$"); ax.set_ylabel(r"$\ell(\ell+1)C_\ell/2\pi$")
    ax.set_title(r"second-order bias on a Gaussian shell ($b_1 = 1.4$)")
    ax.legend(fontsize=7)
    ax = axes[1]
    for i, k in enumerate(("b2", "bs2", "b2+bs2")):
        ax.errorbar(c * (1 + 0.02 * i), binned(d[f"field_{k}"] / d[f"theory_{k}"], edges), yerr=binned(d[f"field_se_{k}"] / d[f"theory_{k}"], edges) / w, fmt="o-", ms=3, color=f"C{i}", label=f"biased field, {k}")
    g = c < 300
    ax.errorbar(c[g] * 1.06, binned(d["gal_q"] / d["theory_b2+bs2"], edges)[g], yerr=(binned(d["gal_q_se"] / d["theory_b2+bs2"], edges) / w)[g], fmt="s-", ms=4, mfc="none", color="C2", label="galaxies, both")
    ax.errorbar(c * 1.08, binned(d["gal_ll"] / d["cl_ll"], edges), yerr=binned(d["gal_ll_se"] / d["cl_ll"], edges) / w, fmt="D-", ms=4, color="C3", label=r"galaxies, log-linear $b = 1.8$ on lognormal")
    ax.plot(c, binned(d["cl_lin_ll"] / d["cl_ll"], edges), ls="--", color="C3", lw=0.8, label=r"log-linear if it were $b^2 C_\ell$")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"multipole $\ell$"); ax.set_ylabel("measured / exact prediction")
    ax.set_title("against the exact correlation-function predictions")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "galaxies_bias.png", dpi=150)

# ---------------------------------------------------------------------------
# hod
# ---------------------------------------------------------------------------


def nfw_u(k, mass, z, h):
    """Fourier transform of the NFW profile truncated at r_200m, normalised to 1 at k = 0."""
    from scipy.special import sici

    c = clustering._duffy_concentration(mass, z, h)
    rho_m = COSMO.omega_m * clustering._RHO_CRIT_H2 * h**2
    r200 = (3.0 * mass / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
    x = k * r200 / c
    si1, ci1 = sici((1.0 + c) * x)
    si0, ci0 = sici(x)
    m_c = np.log1p(c) - c / (1.0 + c)
    return (np.sin(x) * (si1 - si0) - np.sin(c * x) / ((1.0 + c) * x) + np.cos(x) * (ci1 - ci0)) / m_c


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


def section_hod():
    from scipy.special import erf

    h = float(COSMO.h)
    log10_mass = np.arange(11.75, 15.01, 0.1)
    z_halo = np.linspace(0.29, 0.51, 45)
    dens, bias = tinker_tables(log10_mass, z_halo)
    hod = dict(log10_m_min=12.3, sigma_log10_m=0.3, log10_m0=12.3, log10_m1=13.5, alpha_sat=1.0)
    shells = theory.linear_windows(theory.distance_grid(COSMO, 0.3, 0.5, num=3))
    lmax = 3000
    ell = np.arange(lmax + 1)

    # analytic angular halo model with the same ingredients
    chi, _, _, hc = clustering._background(COSMO, z_halo)
    cover = sum(np.interp(z_halo, np.asarray(sh.za), np.asarray(sh.wa), left=0, right=0) for sh in shells)
    mass = 10**log10_mass
    p_c = 0.5 * (1 + erf((log10_mass - hod["log10_m_min"]) / hod["sigma_log10_m"]))
    lam = np.where(mass > 10 ** hod["log10_m0"], np.clip(mass - 10 ** hod["log10_m0"], 0, None) / 10 ** hod["log10_m1"], 0.0) ** hod["alpha_sat"]
    n_h = dens * 0.1 * (chi**2 / hc * cover)[:, None]  # per sr per unit z, (Z, M)
    nbar = np.trapezoid((n_h * p_c * (1 + lam)).sum(1), z_halo)
    one_halo = np.zeros(lmax + 1)
    for iz, z in enumerate(z_halo):
        k = (ell + 0.5) / chi[iz]
        for m in range(mass.size):
            if lam[m] == 0 or n_h[iz, m] == 0:
                continue
            u = nfw_u(k, mass[m], z, h)
            one_halo += np.gradient(z_halo)[iz] * n_h[iz, m] * p_c[m] * (2 * lam[m] * u + lam[m] ** 2 * u**2)
    one_halo /= nbar**2

    n_real = 4
    nside = 64
    zeros = np.zeros((len(shells), 12 * nside**2))
    meas = []
    n_meas = []
    for r in range(n_real):
        cat = clustering.sample_halo_galaxies(zeros, shells, COSMO, z_halo, log10_mass, dens, bias, jax.random.key(r), nthreads=NTHREADS, **hod)
        meas.append(cl(point_alm(cat.ra, cat.dec, lmax)) - 4 * math.pi / cat.size)
        n_meas.append(cat.size)
        print("unclustered", r, cat.size, flush=True)
    meas = np.array(meas)

    # clustered: large-scale bias per shell against the halo-model effective bias
    nside_c, lmax_c = 256, 512
    alm, d_band = next(lognormal_skies(shells, nside_c, lmax_c, 1, 900))
    cat = clustering.sample_halo_galaxies(d_band, shells, COSMO, z_halo, log10_mass, dens, bias, jax.random.key(99), delta_alm=alm, nthreads=NTHREADS, **hod)
    b_meas, b_pred = [], []
    lc = np.arange(lmax_c + 1)
    for s, sh in enumerate(shells):
        sel = cat.shell == s
        g = point_alm(cat.ra[sel], cat.dec[sel], lmax_c)
        b_meas.append(band(cl(g, alm[s]) / cl(alm[s]), lc, 10, 60))
        w = np.interp(z_halo, np.asarray(sh.za), np.asarray(sh.wa), left=0, right=0)[:, None]
        n_s = np.where(cover[:, None] > 0, n_h / np.where(cover > 0, cover, 1.0)[:, None], 0.0) * w
        num = np.trapezoid((n_s * bias * p_c * (1 + lam)).sum(1), z_halo)
        den = np.trapezoid((n_s * p_c * (1 + lam)).sum(1), z_halo)
        b_pred.append(float(num / den))
    res = {
        "config": dict(hod=hod, log10_mass=[float(log10_mass[0]), float(log10_mass[-1]), 0.1], z=[0.3, 0.5], n_real=n_real, mass_function="Tinker08", halo_bias="Tinker10"),
        "nbar_galaxies_per_sr_predicted": float(nbar),
        "nbar_galaxies_per_sr_measured": float(np.mean(n_meas) / (4 * math.pi)),
        "one_halo_measured_over_predicted_ell_100_300": band(meas.mean(0) / one_halo, ell, 100, 300),
        "one_halo_measured_over_predicted_ell_300_1000": band(meas.mean(0) / one_halo, ell, 300, 1000),
        "one_halo_measured_over_predicted_ell_1000_3000": band(meas.mean(0) / one_halo, ell, 1000, 3000),
        "satellite_fraction": float(np.trapezoid((n_h * p_c * lam).sum(1), z_halo) / nbar),
        "large_scale_bias_measured": b_meas,
        "large_scale_bias_predicted": b_pred,
    }
    write("hod", res)
    np.savez(RESULTS / "galaxies_hod.npz", meas=meas.mean(0), meas_se=meas.std(0, ddof=1) / np.sqrt(n_real), one_halo=one_halo, shot=4 * math.pi / np.mean(n_meas))
    plot_hod()


def plot_hod():
    d = np.load(RESULTS / "galaxies_hod.npz")
    ell = np.arange(d["one_halo"].size)
    edges = np.unique(np.round(np.geomspace(20, ell[-1] + 1, 26)).astype(int))
    c = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(ell, d["one_halo"], color="k", lw=1.2, label="angular halo model, one-halo term")
    ax.errorbar(c, binned(d["meas"], edges), yerr=binned(d["meas_se"], edges) / np.sqrt(np.diff(edges)), fmt="o", ms=4, label="halo-occupation draw (shot noise subtracted)")
    ax.axhline(float(d["shot"]), color="0.5", ls="--", lw=0.8, label=r"shot noise $1/\bar n$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"multipole $\ell$"); ax.set_ylabel(r"$C_\ell$")
    ax.set_xlim(15, 3500)
    ax.set_title("satellites around unclustered haloes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "galaxies_hod.png", dpi=150)


# ---------------------------------------------------------------------------
# rsd
# ---------------------------------------------------------------------------


def camb_counts_cls(windows, lmax, rsd, bias=1.5):
    """Linear CAMB number-count spectra for tophat windows in observed redshift, with or without RSD."""
    import camb
    from camb.sources import SplinedSourceWindow

    h = float(COSMO.h)
    pars = camb.set_params(
        H0=100 * h, ombh2=float(COSMO.omega_b) * h**2, omch2=(float(COSMO.omega_m - COSMO.omega_b) - 0.06 / 93.14 / h**2) * h**2,
        mnu=0.06, ns=float(COSMO.n_s), As=2.1e-9, lmax=lmax, WantTransfer=True,
    )
    pars.set_matter_power(redshifts=[0.0], kmax=10.0)
    pars.NonLinear = camb.model.NonLinear_none
    # default accuracy mis-integrates the sharp edges of top-hat source windows (16-24% low)
    pars.set_accuracy(AccuracyBoost=3, lSampleBoost=3, lAccuracyBoost=3)
    res = camb.get_results(pars)
    pars.InitPower.set_params(As=2.1e-9 * (0.811 / res.get_sigma8_0()) ** 2, ns=float(COSMO.n_s))
    pars.Want_CMB = False
    pars.SourceTerms.counts_redshift = rsd
    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_lensing = False
    pars.SourceTerms.counts_velocity = False
    pars.SourceTerms.counts_radial = False
    pars.SourceTerms.counts_timedelay = False
    pars.SourceTerms.counts_ISW = False
    pars.SourceTerms.counts_potential = False
    pars.SourceTerms.counts_evolve = False
    pars.SourceTerms.limber_windows = False
    pars.SourceWindows = [SplinedSourceWindow(z=z, W=w, bias=bias, source_type="counts") for z, w in windows]
    out = camb.get_results(pars).get_source_cls_dict(raw_cl=True)
    return [out[f"W{i + 1}xW{i + 1}"][: lmax + 1] for i in range(len(windows))]


def section_rsd():
    nside, lmax, lmax_v, n_real = 128, 256, 192, 4
    z_grid = np.linspace(0.15, 1.05, 4000)
    nz = ((z_grid > 0.25) & (z_grid < 0.95)).astype(float)
    bins = [(0.50, 0.60), (0.50, 0.53), (0.40, 0.80)]
    b = 1.0  # no clipping of 1 + b delta on lognormal shells
    ell = np.arange(lmax + 1)
    windows = [(z_grid[(z_grid >= lo - 0.01) & (z_grid <= hi + 0.01)], ((z_grid >= lo) & (z_grid < hi)).astype(float)[(z_grid >= lo - 0.01) & (z_grid <= hi + 0.01)]) for lo, hi in bins]
    cc_rsd = np.array(camb_counts_cls(windows, lmax, True, bias=b))
    cc_den = np.array(camb_counts_cls(windows, lmax, False, bias=b))
    res = {"config": dict(nside=nside, lmax=lmax, lmax_velocity=lmax_v, n_real=n_real, bias=b, bins=bins), "shells": {}}
    saved = {"camb_rsd": cc_rsd, "camb_den": cc_den, "bins": np.array(bins)}
    for dx in (40.0, 20.0):
        zb = theory.distance_grid(COSMO, 0.15, 1.05, dx=dx)
        shells = theory.linear_windows(zb)
        cls = np.asarray(theory.shell_cls(COSMO, shells, lmax=lmax, nonlinear=False), dtype=np.float64)
        # the mocks' own projection: galaxies in bin j come from shell s with weight int n_j W_s dz;
        # to first order the velocities move (1 + z_e) v(z_e) / (z2 - z1) of the bin across each edge z_e
        kern = np.zeros((lmax + 1, len(shells), len(shells)))
        kern[: lmax_v + 1] = clustering._velocity_kernel(shells, COSMO, lmax_v)
        proj, pred_rsd = [], []
        for lo, hi in bins:
            nz_j = nz * ((z_grid >= lo) & (z_grid < hi))
            w = np.array([np.trapezoid(*clustering.restrict_nz(z_grid, nz_j, sh)[::-1]) for sh in shells])
            w /= w.sum()
            edge = np.zeros(len(shells))
            for z_e, sign in ((lo, 1.0), (hi, -1.0)):
                for t, (idx, bt) in enumerate(clustering._radial_basis(shells, np.array([z_e]))):
                    if idx.size:
                        edge[t] += sign * (1 + z_e) * bt[0] / (hi - lo)
            a = b * w[None, :] + np.einsum("t,lti->li", edge, kern)
            proj.append(b**2 * np.einsum("i,j,ijl->l", w, w, cls))
            pred_rsd.append(np.einsum("li,lj,ijl->l", a, a, cls))
        c_true = np.zeros((n_real, len(bins), lmax + 1))
        c_obs = np.zeros((n_real, len(bins), lmax + 1))
        t_vel = []
        for r, (alm, d_band) in enumerate(lognormal_skies(shells, nside, lmax, n_real, 500, cls=cls, ncorr=None)):
            cat = clustering.sample_galaxies(d_band, shells, z_grid, nz, 0.3, jax.random.key(r), bias=b, delta_alm=alm, nthreads=NTHREADS)
            t0 = time.perf_counter()
            v_alm = clustering.shell_velocities(alm, shells, COSMO, lmax=lmax_v)
            z_obs = clustering.observed_redshifts(cat.z, cat.ra, cat.dec, v_alm, shells, nthreads=NTHREADS)
            t_vel.append(time.perf_counter() - t0)
            for j, (lo, hi) in enumerate(bins):
                for zz, out in ((cat.z, c_true), (z_obs, c_obs)):
                    sel = (zz >= lo) & (zz < hi)
                    out[r, j] = cl(point_alm(cat.ra[sel], cat.dec[sel], lmax)) - 4 * math.pi / sel.sum()
            print(f"dx {dx} realisation {r}: N = {cat.size}, rms v/c = {np.std(z_obs - cat.z):.2e}", flush=True)
        key = f"dchi_{int(dx)}_mpc"
        res["shells"][key] = {"n_shells": len(shells), "seconds_velocity_and_redshifts": float(np.median(t_vel)), "bins": []}
        for j, (lo, hi) in enumerate(bins):
            r_mock = c_obs[:, j].mean(0) / c_true[:, j].mean(0)
            r_camb = cc_rsd[j] / cc_den[j]
            res["shells"][key]["bins"].append({
                "z": [lo, hi],
                "true_over_shell_projection_ell_20_100": band(c_true[:, j].mean(0) / proj[j], ell, 20, 100),
                "true_over_camb_density_ell_20_100": band(c_true[:, j].mean(0) / cc_den[j], ell, 20, 100),
                "shell_projection_over_camb_density_ell_20_100": band(proj[j] / cc_den[j], ell, 20, 100),
                "rsd_ratio_mock_ell_2_20": band(r_mock, ell, 2, 20), "rsd_ratio_camb_ell_2_20": band(r_camb, ell, 2, 20),
                "rsd_ratio_mock_ell_20_100": band(r_mock, ell, 20, 100), "rsd_ratio_camb_ell_20_100": band(r_camb, ell, 20, 100),
                "rsd_ratio_mock_ell_20_100_se": float(np.std([band(x, ell, 20, 100) for x in c_obs[:, j] / c_true[:, j]], ddof=1) / np.sqrt(n_real)),
                "rsd_ratio_shell_prediction_ell_2_20": band(pred_rsd[j] / proj[j], ell, 2, 20),
                "rsd_ratio_shell_prediction_ell_20_100": band(pred_rsd[j] / proj[j], ell, 20, 100),
            })
        saved[f"c_true_{int(dx)}"] = c_true.mean(0)
        saved[f"c_obs_{int(dx)}"] = c_obs.mean(0)
        saved[f"ratio_{int(dx)}"] = (c_obs / c_true).mean(0)
        saved[f"ratio_se_{int(dx)}"] = (c_obs / c_true).std(0, ddof=1) / np.sqrt(n_real)
        saved[f"proj_{int(dx)}"] = np.array(proj)
        saved[f"pred_rsd_{int(dx)}"] = np.array(pred_rsd)
        write("rsd", res)
    np.savez(RESULTS / "galaxies_rsd.npz", **saved)
    plot_rsd()


def plot_rsd():
    d = np.load(RESULTS / "galaxies_rsd.npz")
    ell = np.arange(d["camb_rsd"].shape[-1])
    edges = np.unique(np.round(np.geomspace(2, ell[-1] + 1, 18)).astype(int))
    c = 0.5 * (edges[1:] + edges[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, (dx, ax) in enumerate(zip((40, 20), axes)):
        for j, (lo, hi) in enumerate(d["bins"]):
            num = binned(d[f"c_obs_{dx}"][j], edges)
            den = binned(d[f"c_true_{dx}"][j], edges)
            err = binned(d[f"ratio_se_{dx}"][j], edges) / np.sqrt(np.diff(edges))
            ax.errorbar(c * (1 + 0.03 * j), num / den, yerr=err, fmt="o", ms=4, color=f"C{j}", label=f"mock, ${lo:.2f} < z < {hi:.2f}$")
            ax.plot(ell[1:], (d["camb_rsd"][j] / d["camb_den"][j])[1:], color=f"C{j}", lw=1.2, label="CAMB, linear Kaiser" if j == 0 else None)
            ax.plot(ell[1:], (d[f"pred_rsd_{dx}"][j] / d[f"proj_{dx}"][j])[1:], color=f"C{j}", lw=0.8, ls="--", label="linear prediction from the shells" if j == 0 else None)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel(r"multipole $\ell$")
        ax.set_ylabel(r"$C_\ell(z_{\rm obs}) / C_\ell(z_{\rm true})$")
        ax.set_title(f"shells {dx} Mpc thick")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "galaxies_rsd.png", dpi=150)

# ---------------------------------------------------------------------------
# magnification
# ---------------------------------------------------------------------------


def section_magnification():
    nside, lmax, n_real = 256, 512, 3
    zb = theory.distance_grid(COSMO, 0.0, 1.5, num=7)
    shells = theory.linear_windows(zb)
    z_eff = jnp.array([sh.zeff for sh in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(sh.za, sh.wa, sh.zeff) for sh in shells])
    chi = theory.comoving_distance(COSMO, z_eff) / (theory.C_KMS / (100.0 * COSMO.h))
    z_grid = np.linspace(0.0, 1.6, 1600)
    z0 = float(shells[4].zeff)
    nz = np.exp(-0.5 * ((z_grid - z0) / 0.04) ** 2)
    alpha = 2.5  # cumulative counts N(>F) ~ F^-alpha at the cut
    n_deep = 0.15
    ell = np.arange(lmax + 1)
    variants = ("deflection_and_flux", "flux_only", "deflection_only", "counts_level")
    expect = {"deflection_and_flux": 2 * (alpha - 1), "flux_only": 2 * alpha, "deflection_only": -2.0, "counts_level": 2 * (alpha - 1)}
    resp = {v: [] for v in variants}
    t_lens = []
    for r, (alm, d_band) in enumerate(lognormal_skies(shells, nside, lmax, n_real, 700)):
        kappa = np.asarray(lensing.born_convergence(jnp.asarray(d_band), z_eff, w_lens, chi, theory.hubble_e(COSMO, z_eff), COSMO.omega_m))
        k_alm = np.stack([np.asarray(sht.map2alm(jnp.asarray(k), lmax, niter=3, nthreads=NTHREADS)) for k in kappa])
        cat = clustering.sample_galaxies(d_band, shells, z_grid, nz, n_deep, jax.random.key(r), delta_alm=alm, nthreads=NTHREADS)
        flux = np.random.default_rng(r).random(cat.size) ** (-1.0 / alpha)
        t0 = time.perf_counter()
        lensed = clustering.lens_galaxies(cat.ra, cat.dec, cat.z, k_alm, shells, nthreads=NTHREADS)
        t_lens.append(time.perf_counter() - t0)
        w = np.zeros(len(shells))
        for i, (idx, wt) in enumerate(clustering._radial_basis(shells, cat.z)):
            w[i] = wt.sum() / cat.size
        k_eff = (w[:, None] * k_alm).sum(0)
        cut = 2.0
        intrinsic = flux > cut
        observed = flux * lensed.magnification > cut
        base = point_alm(cat.ra[intrinsic], cat.dec[intrinsic], lmax)
        maps = {
            "deflection_and_flux": point_alm(lensed.ra[observed], lensed.dec[observed], lmax) - base,
            "flux_only": point_alm(cat.ra[observed], cat.dec[observed], lmax) - base,
            "deflection_only": point_alm(lensed.ra, lensed.dec, lmax) - point_alm(cat.ra, cat.dec, lmax),
        }
        cat_m = clustering.sample_galaxies(d_band, shells, z_grid, nz, n_deep * cut**-alpha, jax.random.key(r), delta_alm=alm,
                                         kappa_shells=kappa, mag_alpha=alpha, nthreads=NTHREADS)
        cat_0 = clustering.sample_galaxies(d_band, shells, z_grid, nz, n_deep * cut**-alpha, jax.random.key(r), delta_alm=alm, nthreads=NTHREADS)
        maps["counts_level"] = point_alm(cat_m.ra, cat_m.dec, lmax) - point_alm(cat_0.ra, cat_0.dec, lmax)
        ckk = cl(k_eff)
        for v in variants:
            resp[v].append(band(cl(maps[v], k_eff), ell, 20, 300) / band(ckk, ell, 20, 300))
        print("realisation", r, {v: resp[v][-1] for v in variants}, flush=True)
    res = {
        "config": dict(nside=nside, lmax=lmax, n_real=n_real, alpha=alpha, z_source=z0, n_deep=n_deep, flux_cut=2.0, ell=[20, 300]),
        "seconds_lens_galaxies": float(np.median(t_lens)),
        "n_galaxies_lensed": int(cat.size),
        "response": {v: dict(measured=float(np.mean(resp[v])), se=float(np.std(resp[v], ddof=1) / np.sqrt(n_real)), expected=expect[v]) for v in variants},
    }
    write("magnification", res)



# ---------------------------------------------------------------------------
# wtheta
# ---------------------------------------------------------------------------


def section_wtheta():
    import treecorr

    nside, lmax = 256, 512
    shells = theory.linear_windows(theory.distance_grid(COSMO, 0.4, 0.8, num=2))[:1]
    z_grid = np.linspace(0.3, 0.9, 300)
    nz = np.ones_like(z_grid)
    b = 1.5
    alm, d_band = next(lognormal_skies(shells, nside, lmax, 1, 4242, ncorr=None))
    ngal = 0.02
    theta = np.geomspace(1.0, 200.0, 21)  # arcmin bin edges
    centres = np.sqrt(theta[1:] * theta[:-1])
    ell = np.arange(lmax + 1)
    c_field = cl(alm[0])
    c_field[0] = 0.0  # the estimator normalises by the realised mean density
    # theory averaged over each bin with the pair-count weight sin(theta)
    sub = np.geomspace(theta[:-1], theta[1:], 16, axis=1)
    p_sub = wigner_d(lmax, 0, 0, np.cos(np.radians(sub.ravel() / 60.0)))
    w_sub = (((2 * ell + 1) / (4 * math.pi) * b**2 * c_field) @ p_sub).reshape(sub.shape)
    wt = np.sin(np.radians(sub / 60.0)) * np.gradient(sub, axis=1)
    w_theory = np.sum(w_sub * wt, axis=1) / np.sum(wt, axis=1)
    out = {}
    rand_ra, rand_dec, _ = clustering.sample_uniform_randoms(5 * ngal, jax.random.key(9), nthreads=NTHREADS)
    corr = dict(min_sep=1.0, max_sep=200.0, nbins=20, sep_units="arcmin", bin_slop=0.02, num_threads=NTHREADS)
    rr = treecorr.NNCorrelation(**corr)
    rcat = treecorr.Catalog(ra=rand_ra, dec=rand_dec, ra_units="deg", dec_units="deg")
    rr.process(rcat)
    for name, kw in (("uniform", {}), ("exact", dict(delta_alm=alm))):
        ws = []
        for r in range(4):
            cat = clustering.sample_galaxies(d_band, shells, z_grid, nz, ngal, jax.random.key(70 + r), bias=b, nthreads=NTHREADS, **kw)
            dcat = treecorr.Catalog(ra=cat.ra, dec=cat.dec, ra_units="deg", dec_units="deg")
            dd = treecorr.NNCorrelation(**corr)
            dr = treecorr.NNCorrelation(**corr)
            dd.process(dcat)
            dr.process(dcat, rcat)
            ws.append(dd.calculateXi(rr=rr, dr=dr)[0])
        out[name] = np.array(ws)
        print(name, flush=True)
    pix_arcmin = math.degrees(math.sqrt(4 * math.pi / (12 * nside**2))) * 60
    res = {"config": dict(nside=nside, lmax=lmax, bias=b, ngal=ngal, pixel_size_arcmin=pix_arcmin, n_real=4, estimator="Landy-Szalay (TreeCorr, bin_slop 0.02)"),
           "theta_arcmin": centres.tolist(), "w_theory": w_theory.tolist()}
    for name, ws in out.items():
        res[f"w_{name}"] = ws.mean(0).tolist()
        res[f"w_{name}_se"] = (ws.std(0, ddof=1) / 2).tolist()
        small = centres < pix_arcmin
        res[f"{name}_over_theory_below_pixel"] = float(np.mean(ws.mean(0)[small] / w_theory[small]))
        res[f"{name}_over_theory_20_100_arcmin"] = float(np.mean((ws.mean(0) / w_theory)[(centres > 20) & (centres < 100)]))
    write("wtheta", res)
    plot_wtheta()


def plot_wtheta():
    d = json.loads((RESULTS / "galaxies_wtheta.json").read_text())
    t = np.array(d["theta_arcmin"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(t, d["w_theory"], color="k", lw=1.2, label=r"input field, $\sum_\ell (2\ell+1)/4\pi\, b^2 C_\ell P_\ell$")
    for i, (name, lab) in enumerate((("exact", "narcissus, exact positions"), ("uniform", "narcissus, uniform in pixel"))):
        axes[0].errorbar(t * (1 + 0.02 * i), d[f"w_{name}"], yerr=d[f"w_{name}_se"], fmt="o", ms=4, color=f"C{i}", label=lab)
        axes[1].errorbar(t * (1 + 0.02 * i), np.array(d[f"w_{name}"]) / d["w_theory"], yerr=np.array(d[f"w_{name}_se"]) / d["w_theory"], fmt="o-", ms=4, color=f"C{i}", label=lab)
    for ax in axes:
        ax.axvline(d["config"]["pixel_size_arcmin"], color="0.5", ls="--", lw=0.8, label="HEALPix pixel size")
        ax.set_xscale("log")
        ax.set_xlabel(r"separation $\theta$ [arcmin]")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$w(\theta)$")
    axes[1].axhline(1, color="k", lw=0.6)
    axes[1].set_ylabel("measured / input field")
    axes[0].set_title("angular correlation function (TreeCorr)")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "galaxies_wtheta.png", dpi=150)


SECTIONS = {"clustering": section_clustering, "bias": section_bias, "hod": section_hod, "rsd": section_rsd, "magnification": section_magnification, "wtheta": section_wtheta}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", choices=sorted(SECTIONS) + ["all"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    names = sorted(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        if args.plot_only:
            globals()[f"plot_{name}"]()
        else:
            SECTIONS[name]()
