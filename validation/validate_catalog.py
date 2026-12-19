"""End-to-end validation suite for `sht.synthesis_points` and `catalog.paint_sources`.

Runs validations (1)-(4):
  (1) Off-grid synthesis at HEALPix pixel centres vs healpy and GLASS.
  (2) Exact value-for-value comparison against sp_validation's mocks/painted.py (PR #543).
  (3) Adjoint dot-product identity and JVP/VJP vs central finite-difference gradient check.
  (4) Catalog pseudo-C_ell of 4M painted galaxies up to lmax=2048 vs theory/realization
      and nearest-pixel lookup (nside=1024 and nside=2048), demonstrating zero pixel-window
      suppression.
"""

from __future__ import annotations

import ast
import json
import os
import time
from pathlib import Path

import camb
import ducc0
import glass
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import lensing, sht
from narcissus.galaxies import catalog

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
SP_PAINTED_ENV = "SP_VALIDATION_PAINTED"


def _load_sp_validation_functions(path: Path) -> dict:
    """Extract verbatim `shear_alm`, `evaluate_alm`, and `paint_shear` from sp_validation PR #543."""
    source = path.read_text()
    tree = ast.parse(source)
    wanted = {"shear_alm", "evaluate_alm", "paint_shear"}
    selected = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict = {"np": np}
    exec(compile(mod, str(path), "exec"), ns)
    return {name: ns[name] for name in wanted}


def _random_alm(rng: np.random.Generator, lmax: int, spin: int = 0) -> np.ndarray:
    size = sht.nalm(lmax)
    ncomp = 1 if spin == 0 else 2
    re = rng.standard_normal((ncomp, size))
    im = rng.standard_normal((ncomp, size))
    im[:, : lmax + 1] = 0.0
    ell, _ = sht.alm_ell_m(lmax)
    alm = (re + 1j * im) / (ell[None, :] + 10.0) ** 1.5
    if spin == 2:
        alm[:, ell < 2] = 0.0
    else:
        alm[:, 0] = 0.0
    return alm[0] if spin == 0 else alm


def _random_sky_positions(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n)))
    return ra, dec


def _camb_kappa_cl(lmax: int) -> np.ndarray:
    """Compute a realistic cosmic-shear convergence power spectrum C_ell^{kk} with CAMB."""
    pars = camb.set_params(
        H0=67.4,
        ombh2=0.0224,
        omch2=0.120,
        mnu=0.06,
        omk=0.0,
        ns=0.965,
        As=2.1e-9,
        lmax=lmax,
        Want_CMB=False,
    )
    pars.NonLinear = camb.model.NonLinear_both
    pars.SourceTerms.limber_windows = True
    z = np.linspace(0.01, 2.5, 250)
    nz = (z / 0.5) ** 2 * np.exp(-((z / 0.5) ** 1.5))
    pars.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=z, W=nz, source_type="lensing")
    ]
    results = camb.get_results(pars)
    # get_source_cls_dict returns l(l+1)/(2pi) C_l by default unless raw_cl=True
    cls = results.get_source_cls_dict(lmax=lmax, raw_cl=True)
    cl_kk = np.asarray(cls["W1xW1"][: lmax + 1], dtype=np.float64)
    cl_kk[:2] = 0.0
    return cl_kk


def _draw_gaussian_alm(rng: np.random.Generator, cl: np.ndarray) -> np.ndarray:
    lmax = len(cl) - 1
    ell, m = sht.alm_ell_m(lmax)
    alm = (rng.standard_normal(len(ell)) + 1j * rng.standard_normal(len(ell))) * np.sqrt(
        np.maximum(cl[ell], 0.0) / 2.0
    )
    m0 = m == 0
    alm[m0] = alm[m0].real * np.sqrt(2.0)
    return alm


def catalog_pseudo_cl(
    ra: np.ndarray,
    dec: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    weight: np.ndarray,
    lmax: int,
    *,
    spin2: str = "IAU",
    nthreads: int = 4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Unpixelized catalog pseudo-C_ell via `sht.adjoint_synthesis_points` (zero pixel window).

    Computes the exact discrete harmonic transform of weighted spin-2 ellipticities
    on the full sphere and subtracts the exact analytic shot/shape noise floor
    `N_ell = (2*pi / W^2) * sum_i w_i^2 (e1_i^2 + e2_i^2)`.
    """
    sign = -1.0 if spin2 == "IAU" else 1.0
    w = np.asarray(weight, dtype=np.float64)
    w_sum = float(np.sum(w))
    w2_sum = float(np.sum(w * w))
    e1_hp = np.asarray(e1, dtype=np.float64)
    e2_hp = sign * np.asarray(e2, dtype=np.float64)
    vals = jnp.asarray(np.stack([w * e1_hp, w * e2_hp], axis=0))
    alm_tilde = sht.adjoint_synthesis_points(
        vals, jnp.asarray(ra), jnp.asarray(dec), lmax=lmax, spin=2, nthreads=nthreads
    )
    scale = 4.0 * np.pi / w_sum
    alm_tilde = alm_tilde * scale
    cl_ee_raw = np.asarray(sht.alm2cl(alm_tilde[0], lmax=lmax))
    cl_bb_raw = np.asarray(sht.alm2cl(alm_tilde[1], lmax=lmax))

    shot = (2.0 * np.pi / (w_sum * w_sum)) * float(np.sum((w * w) * (e1_hp * e1_hp + e2_hp * e2_hp)))
    norm = 1.0 - w2_sum / (w_sum * w_sum)
    cl_ee = (cl_ee_raw - shot) / norm
    cl_bb = (cl_bb_raw - shot) / norm
    cl_ee[:2] = 0.0
    cl_bb[:2] = 0.0
    return cl_ee, cl_bb, shot / norm


def validate_1_pixel_centers(nthreads: int = 4) -> dict:
    """Validation (1): agreement at HEALPix pixel centers vs healpy and GLASS."""
    nside, lmax = 128, 256
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(101)
    ra, dec = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    ra_j, dec_j = jnp.asarray(ra), jnp.asarray(dec)

    out = {"nside": nside, "lmax": lmax, "npix": npix, "cases": {}}
    for spin in (0, 2):
        alm = _random_alm(rng, lmax, spin=spin)
        ref_hp = (
            hp.alm2map(alm, nside, lmax=lmax, pol=False)
            if spin == 0
            else np.stack(hp.alm2map_spin([alm[0], alm[1]], nside, 2, lmax))
        )
        rms_ref = float(np.sqrt(np.mean(ref_hp**2)))
        for eps in (1e-10, 1e-12):
            vals = np.asarray(
                sht.synthesis_points(
                    jnp.asarray(alm), ra_j, dec_j, lmax=lmax, spin=spin, epsilon=eps, nthreads=nthreads
                )
            )
            diff = vals - ref_hp
            out["cases"][f"spin{spin}_f64_eps{eps:.0e}"] = {
                "max_abs": float(np.max(np.abs(diff))),
                "rms_abs": float(np.sqrt(np.mean(diff**2))),
                "rel_rms": float(np.sqrt(np.mean(diff**2)) / rms_ref),
                "max_rel_to_rms": float(np.max(np.abs(diff)) / rms_ref),
            }
        # float32 case
        vals32 = np.asarray(
            sht.synthesis_points(
                jnp.asarray(alm, dtype=jnp.complex64),
                ra_j,
                dec_j,
                lmax=lmax,
                spin=spin,
                nthreads=nthreads,
            )
        )
        diff32 = vals32.astype(np.float64) - ref_hp
        out["cases"][f"spin{spin}_f32_eps1e-05"] = {
            "max_abs": float(np.max(np.abs(diff32))),
            "rms_abs": float(np.sqrt(np.mean(diff32**2))),
            "rel_rms": float(np.sqrt(np.mean(diff32**2)) / rms_ref),
        }

    # GLASS galaxy_shear at pixel centers
    kappa_alm = _random_alm(rng, lmax, spin=0) * 0.05
    shear_alm = np.asarray(lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm), lmax=lmax))
    kappa_map = hp.alm2map(kappa_alm, nside, lmax=lmax, pol=False)
    g1_map, g2_map = hp.alm2map_spin([shear_alm[0], shear_alm[1]], nside, 2, lmax)
    e_mod = rng.uniform(0.0, 0.5, size=npix)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=npix)
    eps_int = e_mod * np.exp(1j * angles)

    for reduced, comp in ((True, "seitz_schneider"), (False, "linear")):
        obs_glass = glass.galaxy_shear(
            ra, dec, eps_int, kappa_map, g1_map, g2_map, reduced_shear=reduced
        )
        painted = catalog.paint_sources(
            ra_j,
            dec_j,
            jnp.asarray(e_mod),
            kappa_alm=jnp.asarray(kappa_alm),
            rotation_angle=jnp.asarray(angles),
            reduced_shear=reduced,
            composition=comp,
            spin2="HEALPix",
            epsilon=1e-12,
            nthreads=nthreads,
        )
        de = (np.asarray(painted.e1) - obs_glass.real) + 1j * (
            np.asarray(painted.e2) - obs_glass.imag
        )
        out["cases"][f"glass_galaxy_shear_reduced={reduced}_{comp}"] = {
            "max_abs": float(np.max(np.abs(de))),
            "rms_abs": float(np.sqrt(np.mean(np.abs(de) ** 2))),
        }

    return out


def validate_2_sp_validation(nthreads: int = 4) -> dict:
    """Validation (2): exact value-for-value match against sp_validation/mocks/painted.py."""
    raw = os.environ.get(SP_PAINTED_ENV)
    if not raw or not Path(raw).exists():
        return {"skipped": f"Set {SP_PAINTED_ENV} to sp_validation's mocks/painted.py to run this check."}
    sp_funcs = _load_sp_validation_functions(Path(raw))
    lmax = 512
    n_pts = 100_000
    rng = np.random.default_rng(202)
    kappa_alm = _random_alm(rng, lmax, spin=0) * 0.05
    ra, dec = _random_sky_positions(rng, n_pts)
    e1_in = rng.normal(0.0, 0.25, size=n_pts)
    e2_in = rng.normal(0.0, 0.25, size=n_pts)
    weight = rng.uniform(0.5, 2.0, size=n_pts)

    e_alm_sp = sp_funcs["shear_alm"](kappa_alm)
    kap_sp = sp_funcs["evaluate_alm"](kappa_alm[None, :], ra, dec, epsilon=1e-10, nthreads=nthreads)[0]
    gam_sp = sp_funcs["evaluate_alm"](
        np.stack([e_alm_sp, np.zeros_like(e_alm_sp)]), ra, dec, epsilon=1e-10, nthreads=nthreads
    )

    out = {"lmax": lmax, "n_pts": n_pts, "cases": {}}
    for spin2, pol_factor in (("IAU", -1), ("HEALPix", 1)):
        for reduced, shear_mode in ((False, "gamma"), (True, "reduced")):
            rng_sp = np.random.default_rng(np.random.SeedSequence(777, spawn_key=(1,)))
            rng_copy = np.random.default_rng(np.random.SeedSequence(777, spawn_key=(1,)))
            theta_rot = rng_copy.uniform(0.0, np.pi, size=n_pts)

            ref = sp_funcs["paint_shear"](
                e1_in,
                e2_in,
                (kap_sp, gam_sp[0], gam_sp[1]),
                rng_sp,
                shear=shear_mode,
                pol_factor=pol_factor,
            )
            ours = catalog.paint_sources(
                jnp.asarray(ra),
                jnp.asarray(dec),
                jnp.asarray(np.hypot(e1_in, e2_in)),
                jnp.asarray(weight),
                kappa_alm=jnp.asarray(kappa_alm),
                rotation_angle=jnp.asarray(2.0 * theta_rot),
                reduced_shear=reduced,
                composition="seitz_schneider",
                spin2=spin2,
                epsilon=1e-10,
                nthreads=nthreads,
            )
            col_errs = {}
            for col in ("kappa_true", "g1_true", "g2_true", "e1_noise", "e2_noise", "e1", "e2"):
                diff = np.asarray(getattr(ours, col)) - ref[col]
                col_errs[col] = {
                    "max_abs": float(np.max(np.abs(diff))),
                    "rms_abs": float(np.sqrt(np.mean(diff**2))),
                }
            out["cases"][f"spin2={spin2}_shear={shear_mode}"] = col_errs
    return out


def validate_3_adjoint_and_gradients(nthreads: int = 4) -> dict:
    """Validation (3): adjoint dot-product identity and FD gradient step-size scan."""
    rng = np.random.default_rng(303)
    out: dict = {"adjoint": {}, "fd_scan": {}}

    # Adjoint dot-product test at lmax=128, N=50,000
    lmax_adj, n_adj = 128, 50_000
    ra_a, dec_a = _random_sky_positions(rng, n_adj)
    ra_aj, dec_aj = jnp.asarray(ra_a), jnp.asarray(dec_a)
    for spin in (0, 2):
        alm = jnp.asarray(_random_alm(rng, lmax_adj, spin=spin))
        v = jnp.asarray(rng.standard_normal((n_adj,) if spin == 0 else (2, n_adj)))
        for eps in (1e-10, 1e-5):
            fwd = sht.synthesis_points(
                alm, ra_aj, dec_aj, lmax=lmax_adj, spin=spin, epsilon=eps, nthreads=nthreads
            )
            adj = sht.adjoint_synthesis_points(
                v, ra_aj, dec_aj, lmax=lmax_adj, spin=spin, epsilon=eps, nthreads=nthreads
            )
            lhs = float(jnp.sum(fwd * v))
            rhs = float(sht.alm_inner_product(alm, adj, lmax=lmax_adj))
            out["adjoint"][f"spin{spin}_eps{eps:.0e}"] = {
                "lhs": lhs,
                "rhs": rhs,
                "rel_err": abs(lhs - rhs) / max(abs(lhs), 1e-30),
            }

    # Finite-difference gradient scan on a 2-bin Seitz-Schneider reduced-shear loss
    lmax_g, nbins, n_g = 32, 2, 2_000
    n_real = 2 * sht.nalm(lmax_g) - lmax_g - 1
    x0 = jnp.asarray(0.015 * rng.standard_normal((nbins, n_real)))
    ra_g, dec_g = _random_sky_positions(rng, n_g)
    ra_gj, dec_gj = jnp.asarray(ra_g), jnp.asarray(dec_g)
    e_mod = jnp.asarray(rng.uniform(0.05, 0.45, size=n_g))
    weight = jnp.asarray(rng.uniform(0.5, 2.0, size=n_g))
    tomo_bin = rng.integers(0, nbins, size=n_g)
    key = jax.random.PRNGKey(42)
    target_e1 = jnp.asarray(rng.normal(0.0, 0.25, size=n_g))
    target_e2 = jnp.asarray(rng.normal(0.0, 0.25, size=n_g))

    def loss(real_kappa_alms):
        kappa_alm = sht.real_to_complex_alm(real_kappa_alms, lmax_g)
        cat = catalog.paint_sources(
            ra_gj,
            dec_gj,
            e_mod,
            weight,
            kappa_alm=kappa_alm,
            tomo_bin=tomo_bin,
            key=key,
            reduced_shear=True,
            composition="seitz_schneider",
            spin2="IAU",
            lmax=lmax_g,
            nthreads=nthreads,
        )
        return 0.5 * jnp.sum(cat.weight * ((cat.e1 - target_e1) ** 2 + (cat.e2 - target_e2) ** 2))

    loss_jit = jax.jit(loss)
    grad_jit = jax.jit(jax.grad(loss))
    g = grad_jit(x0)

    n_dirs = 8
    dirs = []
    jvp_vs_vjp = []
    for _ in range(n_dirs):
        v = jnp.asarray(rng.standard_normal(x0.shape))
        v = v / jnp.linalg.norm(v)
        dirs.append(v)
        _, jvp_val = jax.jvp(loss_jit, (x0,), (v,))
        grad_dir = float(jnp.sum(g * v))
        jvp_vs_vjp.append(abs(float(jvp_val) - grad_dir) / max(abs(grad_dir), 1e-30))

    eps_grid = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
    fd_rel_errs = []
    for eps_fd in eps_grid:
        errs = []
        for v in dirs:
            grad_dir = float(jnp.sum(g * v))
            fd_val = float((loss_jit(x0 + eps_fd * v) - loss_jit(x0 - eps_fd * v)) / (2.0 * eps_fd))
            errs.append(abs(grad_dir - fd_val) / max(abs(grad_dir), 1e-30))
        fd_rel_errs.append(float(np.max(errs)))

    out["fd_scan"] = {
        "lmax": lmax_g,
        "nbins": nbins,
        "n_pts": n_g,
        "n_dirs": n_dirs,
        "max_jvp_vs_vjp_rel": float(np.max(jvp_vs_vjp)),
        "eps_grid": eps_grid,
        "max_fd_rel_err": fd_rel_errs,
    }

    # Plot gradient FD scan
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog(eps_grid, fd_rel_errs, "o-", label="max |grad - FD| / |grad| (8 random dirs)")
    ax.axhline(
        out["fd_scan"]["max_jvp_vs_vjp_rel"],
        color="C2",
        ls="--",
        label=f"max |JVP - VJP| / |VJP| = {out['fd_scan']['max_jvp_vs_vjp_rel']:.1e}",
    )
    ax.set_xlabel(r"Central finite-difference step $\varepsilon_{\mathrm{FD}}$")
    ax.set_ylabel("Max relative error")
    ax.set_title(
        f"Autodiff vs FD: 2-bin Seitz-Schneider loss ($\\ell_{{\\max}}={lmax_g}$, $N={n_g}$)",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "paint_grad_check.png")
    plt.close(fig)

    return out


def validate_4_pseudo_cl_no_pixel_window(nthreads: int = 4) -> dict:
    """Validation (4): catalog pseudo-C_ell of 4M painted points vs theory and NGP lookup."""
    lmax = 2048
    n_pts = 4_000_000
    t0 = time.perf_counter()
    cl_kk_th = _camb_kappa_cl(lmax)
    ell = np.arange(lmax + 1, dtype=np.float64)
    spin_fac = np.zeros_like(ell)
    spin_fac[2:] = (ell[2:] + 2.0) * (ell[2:] - 1.0) / (ell[2:] * (ell[2:] + 1.0))
    cl_ee_th = cl_kk_th * spin_fac

    rng = np.random.default_rng(404)
    kappa_alm = _draw_gaussian_alm(rng, cl_kk_th)
    shear_alm = np.asarray(lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_alm), lmax=lmax))
    cl_ee_real = hp.alm2cl(shear_alm[0], lmax=lmax)

    ra, dec = _random_sky_positions(rng, n_pts)
    weight = rng.lognormal(0.0, 0.3, size=n_pts)
    # Realistic shape moduli (Rayleigh sigma_e=0.26 per component)
    e_mod_real = np.clip(np.hypot(rng.normal(0.0, 0.26, size=n_pts), rng.normal(0.0, 0.26, size=n_pts)), 0.0, 0.85)
    # Also test a low-noise Seitz-Schneider catalogue (sigma_e=0.02) to resolve high-ell noisy recovery cleanly
    e_mod_low = np.clip(np.hypot(rng.normal(0.0, 0.02, size=n_pts), rng.normal(0.0, 0.02, size=n_pts)), 0.0, 0.2)

    # 1. Off-grid painting with narcissus.galaxies.catalog.paint_sources
    painted_gamma = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(e_mod_real),
        jnp.asarray(weight),
        kappa_alm=jnp.asarray(kappa_alm),
        key=jax.random.PRNGKey(404),
        reduced_shear=False,
        composition="seitz_schneider",
        spin2="IAU",
        lmax=lmax,
        nthreads=nthreads,
    )
    painted_reduced = catalog.paint_sources(
        jnp.asarray(ra),
        jnp.asarray(dec),
        jnp.asarray(e_mod_low),
        jnp.asarray(weight),
        kappa_alm=jnp.asarray(kappa_alm),
        key=jax.random.PRNGKey(405),
        reduced_shear=True,
        composition="seitz_schneider",
        spin2="IAU",
        lmax=lmax,
        nthreads=nthreads,
    )

    cl_ee_offgrid_true, cl_bb_offgrid_true, shot_true = catalog_pseudo_cl(
        ra,
        dec,
        np.asarray(painted_gamma.g1_true),
        np.asarray(painted_gamma.g2_true),
        weight,
        lmax,
        spin2="IAU",
        nthreads=nthreads,
    )
    cl_ee_offgrid_noisy, cl_bb_offgrid_noisy, shot_noisy = catalog_pseudo_cl(
        ra,
        dec,
        np.asarray(painted_gamma.e1),
        np.asarray(painted_gamma.e2),
        weight,
        lmax,
        spin2="IAU",
        nthreads=nthreads,
    )
    cl_ee_offgrid_red, cl_bb_offgrid_red, shot_red = catalog_pseudo_cl(
        ra,
        dec,
        np.asarray(painted_reduced.e1),
        np.asarray(painted_reduced.e2),
        weight,
        lmax,
        spin2="IAU",
        nthreads=nthreads,
    )

    # 2. Nearest-pixel lookup at nside=1024 and nside=2048 from the exact same shear_alm
    ngp_results = {}
    for nside_ngp in (1024, 2048):
        g1_map, g2_map = hp.alm2map_spin([shear_alm[0], shear_alm[1]], nside_ngp, 2, lmax)
        ipix = hp.ang2pix(nside_ngp, ra, dec, lonlat=True)
        g1_ngp = g1_map[ipix]
        g2_ngp = -g2_map[ipix]  # IAU convention
        cl_ee_ngp, cl_bb_ngp, _ = catalog_pseudo_cl(
            ra, dec, g1_ngp, g2_ngp, weight, lmax, spin2="IAU", nthreads=nthreads
        )
        pw0, pw2 = hp.pixwin(
            nside_ngp, lmax=lmax, pol=True, datapath=os.environ.get("HEALPY_DATAPATH")
        )
        ngp_results[nside_ngp] = {
            "cl_ee": cl_ee_ngp,
            "cl_bb": cl_bb_ngp,
            "pw0_sq": pw0**2,
            "pw2_sq": pw2**2,
        }

    # Bin into bandpowers for clean visualization & summary stats
    edges = np.array([10, 30, 60, 100, 160, 240, 350, 500, 700, 950, 1200, 1450, 1700, 1900, 2049])
    ell_mid = 0.5 * (edges[:-1] + edges[1:] - 1)

    def bin_cl(cl_arr):
        out_b = np.empty(len(edges) - 1)
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            w_l = 2.0 * ell[lo:hi] + 1.0
            out_b[i] = np.sum(w_l * cl_arr[lo:hi]) / np.sum(w_l)
        return out_b

    b_th = bin_cl(cl_ee_th)
    b_real = bin_cl(cl_ee_real)
    b_off_true = bin_cl(cl_ee_offgrid_true)
    b_off_red = bin_cl(cl_ee_offgrid_red)
    b_off_bb = bin_cl(cl_bb_offgrid_true)
    b_red_bb = bin_cl(cl_bb_offgrid_red)
    b_ngp_1024 = bin_cl(ngp_results[1024]["cl_ee"])
    b_ngp_2048 = bin_cl(ngp_results[2048]["cl_ee"])
    b_pw0_1024 = bin_cl(ngp_results[1024]["pw0_sq"])
    b_pw0_2048 = bin_cl(ngp_results[2048]["pw0_sq"])

    # Also verify realistic-noise (sigma_e=0.26) shot noise subtraction accuracy on BB (pure noise)
    raw_bb_mean = float(np.mean(cl_bb_offgrid_noisy[100:2000] + shot_noisy))
    bb_resid_over_shot = float(np.mean(cl_bb_offgrid_noisy[100:2000]) / shot_noisy)

    # Plot
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )
    fac = ell_mid * (ell_mid + 1.0) / (2.0 * np.pi)
    ax1.loglog(ell[10:], ell[10:] * (ell[10:] + 1) / (2 * np.pi) * cl_ee_th[10:], "k--", label="CAMB theory $C_\\ell^{EE}$")
    ax1.loglog(ell_mid, fac * b_real, "k-", alpha=0.8, label="Input alm realization $C_\\ell^{EE}$")
    ax1.loglog(ell_mid, fac * b_off_true, "o", ms=5, color="C0", label="Off-grid paint_sources ($g_{\\mathrm{true}}$, 4M pts)")
    ax1.loglog(ell_mid, fac * b_off_red, "s", ms=4.5, mfc="none", color="C2", label="Off-grid paint_sources (reduced + S-S, $\\sigma_e=0.02$)")
    ax1.loglog(ell_mid, fac * b_ngp_1024, "^-", ms=5, color="C3", label="Nearest-pixel lookup (nside=1024)")
    ax1.loglog(ell_mid, fac * b_ngp_2048, "v-", ms=5, color="C1", label="Nearest-pixel lookup (nside=2048)")
    ax1.set_ylabel(r"$\ell(\ell+1) C_\ell^{EE} / 2\pi$")
    ax1.set_title(f"Catalog pseudo-$C_\\ell$ ({n_pts // 1_000_000}M galaxies, $\\ell_{{\\max}}={lmax}$): off-grid vs nearest-pixel")
    ax1.legend(frameon=False, loc="lower left")

    ax2.axhline(1.0, color="k", ls="--")
    ax2.plot(ell_mid, b_off_true / b_real, "o-", ms=5, color="C0", label="Off-grid paint_sources ($g_{\\mathrm{true}}$)")
    ax2.plot(ell_mid, b_off_red / b_real, "s--", ms=4.5, mfc="none", color="C2", label="Off-grid paint_sources (reduced + S-S)")
    ax2.plot(ell_mid, b_ngp_1024 / b_real, "^-", ms=5, color="C3", label="NGP nside=1024")
    ax2.plot(ell[10:], ngp_results[1024]["pw0_sq"][10:], ":", color="C3", label=r"HEALPix $w_0(\ell)^2$ (nside=1024)")
    ax2.plot(ell_mid, b_ngp_2048 / b_real, "v-", ms=5, color="C1", label="NGP nside=2048")
    ax2.plot(ell[10:], ngp_results[2048]["pw0_sq"][10:], ":", color="C1", label=r"HEALPix $w_0(\ell)^2$ (nside=2048)")
    ax2.set_xscale("log")
    ax2.set_xlim(10, lmax)
    ax2.set_ylim(0.55, 1.08)
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"$\hat{C}_\ell^{EE} / C_\ell^{EE,\mathrm{real}}$")
    ax2.legend(frameon=False, ncol=2, loc="lower left")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "paint_pseudo_cl_pixel_window.png")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    return {
        "lmax": lmax,
        "n_pts": n_pts,
        "elapsed_s": elapsed,
        "ell_mid": ell_mid.tolist(),
        "ratio_offgrid_true": (b_off_true / b_real).tolist(),
        "ratio_offgrid_reduced_ss": (b_off_red / b_real).tolist(),
        "ratio_ngp_1024": (b_ngp_1024 / b_real).tolist(),
        "pw0_sq_1024": b_pw0_1024.tolist(),
        "ratio_ngp_2048": (b_ngp_2048 / b_real).tolist(),
        "pw0_sq_2048": b_pw0_2048.tolist(),
        "max_abs_offgrid_true_bb_over_ee": float(np.max(np.abs(b_off_bb) / b_real)),
        "max_abs_reduced_bb_over_ee": float(np.max(np.abs(b_red_bb) / b_real)),
        "high_ell_ratio_offgrid_true": float(b_off_true[-1] / b_real[-1]),
        "high_ell_ratio_offgrid_reduced_ss": float(b_off_red[-1] / b_real[-1]),
        "high_ell_ratio_ngp_1024": float(b_ngp_1024[-1] / b_real[-1]),
        "high_ell_pw0_sq_1024": float(b_pw0_1024[-1]),
        "high_ell_ratio_ngp_2048": float(b_ngp_2048[-1] / b_real[-1]),
        "high_ell_pw0_sq_2048": float(b_pw0_2048[-1]),
        "noisy_sigma0p26_shot_analytic": float(shot_noisy),
        "noisy_sigma0p26_raw_bb_mean_100_2000": raw_bb_mean,
        "noisy_sigma0p26_bb_resid_over_shot": bb_resid_over_shot,
    }


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))

    print("=== Running Validation (1): HEALPix pixel centers vs healpy/GLASS ===", flush=True)
    v1 = validate_1_pixel_centers(nthreads=nthreads)
    print(json.dumps(v1, indent=2), flush=True)

    print("=== Running Validation (2): sp_validation/mocks/painted.py (PR #543) ===", flush=True)
    v2 = validate_2_sp_validation(nthreads=nthreads)
    print(json.dumps(v2, indent=2), flush=True)

    print("=== Running Validation (3): adjoint dot-product & FD gradient scan ===", flush=True)
    v3 = validate_3_adjoint_and_gradients(nthreads=nthreads)
    print(json.dumps(v3, indent=2), flush=True)

    print("=== Running Validation (4): 4M-point catalog pseudo-C_ell vs theory & NGP ===", flush=True)
    v4 = validate_4_pseudo_cl_no_pixel_window(nthreads=nthreads)
    print(json.dumps(v4, indent=2), flush=True)

    summary = {"v1_pixel_centers": v1, "v2_sp_validation": v2, "v3_adjoint_grad": v3, "v4_pseudo_cl": v4}
    (RESULTS_DIR / "catalog_validation.json").write_text(json.dumps(summary, indent=2))
    print("Saved validation/results/catalog_validation.json and docs/figures/*.png", flush=True)


if __name__ == "__main__":
    import os

    main()
