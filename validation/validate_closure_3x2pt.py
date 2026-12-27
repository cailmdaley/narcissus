"""End-to-end 3x2pt closure-to-cosmology validation for `narcissus`.

Validates that the forward-modeling tools compose from cosmology to discrete
tomographic lens and source catalogues on a cut sky with spatially varying
depth, through an external pseudo-C_l estimator (NaMaster catalog fields),
back to recovered cosmological and nuisance parameters through `narcissus.cosmology.spectra`
with JAX gradients (MAP + Laplace and BlackJAX NUTS).

Subcommands (run from repository root via `validation/slurm/run.sh` with `pymaster` and
the `narcissus[inference]` extra installed):

- `setup`: build the synthetic UNIONS-like footprint (~3,600 deg^2 with bright-
  star holes and spatially varying depth), 94 top-hat 60-Mpc matter shells,
  solved lognormal Gaussian spectra, NaMaster workspaces + bandpower windows,
  analytic Gaussian covariance, and shell-discretization comparison.
- `mocks --start I --count K`: generate K independent 3x2pt mock catalogues
  (lognormal shells -> Born lensing + NLA IA -> projected lens sampling +
  per-galaxy `lens_galaxies` deflection/magnification + depth flux cut ->
  source painting with reduced shear, NLA IA, Seitz-Schneider composition and
  shape noise) and measure all 28 auto/cross bandpowers with NaMaster catalog
  fields (plus the wrong-mask control from the same catalogues, and a per-shell
  linear-bias clipping ablation on the first 8 mocks).
- `fit --mode {fiducial,nomag,badmask} --start I --count K`: fit the 7-parameter
  3x2pt model (Omega_m, sigma_8, A_IA, eta_IA, b_0, b_1, b_2) with gradient-
  based MAP + Laplace and full BlackJAX NUTS.
- `scalecuts`: scan clustering/GGL and cosmic-shear ell_max cuts across the
  ensemble to verify scale-cut stability.
- `summarize`: compile ensemble recovery biases, 68%/95% coverage, PIT ranks,
  covariance comparison, null tests, controls, timings and memory into
  `validation/results/closure/*.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist, kstest

jax.config.update("jax_enable_x64", True)

try:
    import pymaster as nmt
except ImportError:
    nmt = None
from narcissus.cosmology import spectra, theory
from narcissus.fields import alignments, lensing, lognormal, sht
from narcissus.galaxies import catalog, clustering
from narcissus.inference import sample, unconstrain
from narcissus.observe import selection

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("CLOSURE_SCRATCH", "/scratch/cdaley/narcissus-campaign/closure"))
DATA_DIR = SCRATCH / "data"
WS_DIR = DATA_DIR / "workspaces"
MOCK_DIR = DATA_DIR / "mocks"
FIT_DIR = DATA_DIR / "fits"
RESULTS_DIR = ROOT / "validation" / "results" / "closure"
NTHREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

# ---------------------------------------------------------------------------
# Survey & fiducial cosmology specification (synthetic, UNIONS-like)
# ---------------------------------------------------------------------------

NSIDE = 1024
LMAX = 1536
ELLS = np.arange(LMAX + 1)
ELL_LIMBER = 400
SHELL_DX_MPC = 60.0
Z_MAX_SHELLS = 2.2
NCORR = 3
NCORR_FULL_BELOW = 40
GL_OVERSAMPLE = 1.25

# 11 bandpowers spanning 30 <= ell <= 1536 (last bin is buffer up to band limit)
BP_EDGES = np.array([30, 55, 90, 140, 200, 280, 380, 520, 700, 950, 1250, LMAX + 1], dtype=int)
N_BP = len(BP_EDGES) - 1
# Fiducial scale cuts: clustering & GGL ell < 380 (first 6 bins), shear ell < 1250 (first 10 bins)
FID_LMAX_G = 380
FID_LMAX_E = 1250

FID_COSMO = dict(
    omega_m=0.315,
    omega_b=0.049,
    h=0.674,
    n_s=0.965,
    sigma_8=0.811,
    A_s=None,
    w0=-1.0,
    m_nu=0.06,
)

Z_GRID = np.linspace(0.0, 2.2, 441)
DZ_GRID = np.gradient(Z_GRID)

# 3 tomographic lens bins: (z0, sigma_z, linear bias b_1, mag slope s = d log10 N / dm, ngal [arcmin^-2])
LENS_SPEC = [
    (0.28, 0.08, 1.4, 0.7, 0.20),
    (0.46, 0.09, 1.7, 0.9, 0.20),
    (0.65, 0.10, 2.0, 1.1, 0.20),
]
N_LENS = len(LENS_SPEC)
B_LENS_TRUE = np.array([x[2] for x in LENS_SPEC], dtype=np.float64)
S_LENS_TRUE = np.array([x[3] for x in LENS_SPEC], dtype=np.float64)
NGAL_LENS = np.array([x[4] for x in LENS_SPEC], dtype=np.float64)

# 4 UNIONS-like source bins: (z0, sigma_z, ngal [arcmin^-2]), total 8.0 arcmin^-2
SRC_SPEC = [
    (0.35, 0.12, 2.0),
    (0.58, 0.14, 2.0),
    (0.82, 0.16, 2.0),
    (1.15, 0.22, 2.0),
]
N_SRC = len(SRC_SPEC)
NGAL_SRC = np.array([x[2] for x in SRC_SPEC], dtype=np.float64)
SIGMA_E = 0.26
A_IA_TRUE = 0.8
ETA_IA_TRUE = 1.0
Z_PIVOT_IA = 0.62

N_TRACERS = N_LENS + N_SRC
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2

PARAM_NAMES = ["omega_m", "sigma_8", "A_IA", "eta_IA", "b0", "b1", "b2"]
THETA_TRUE = np.array(
    [FID_COSMO["omega_m"], FID_COSMO["sigma_8"], A_IA_TRUE, ETA_IA_TRUE, *B_LENS_TRUE],
    dtype=np.float64,
)
S8_TRUE = float(FID_COSMO["sigma_8"] * math.sqrt(FID_COSMO["omega_m"] / 0.3))
PRIOR_LO = np.array([0.15, 0.55, -4.0, -5.0, 0.5, 0.5, 0.5], dtype=np.float64)
PRIOR_HI = np.array([0.55, 1.15, 4.0, 5.0, 3.5, 3.5, 3.5], dtype=np.float64)

# Ordered 3x2pt pairs: gg (3 autos), gE (12 lens x src), EE (10 src x src) = 25 pairs
# (we also measure & store all 28 pairs including the 3 lens-lens cross-spectra)
PAIRS_GG_ALL = [(i, j) for i in range(N_LENS) for j in range(i, N_LENS)]
PAIRS_GG_AUTO = [(i, i) for i in range(N_LENS)]
PAIRS_GE = [(i, N_LENS + j) for i in range(N_LENS) for j in range(N_SRC)]
PAIRS_EE = [(N_LENS + i, N_LENS + j) for i in range(N_SRC) for j in range(i, N_SRC)]
PAIRS_ALL = PAIRS_GG_ALL + PAIRS_GE + PAIRS_EE  # 6 + 12 + 10 = 28 pairs
PAIRS_3X2 = PAIRS_GG_AUTO + PAIRS_GE + PAIRS_EE  # 3 + 12 + 10 = 25 pairs


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _gauss_nz(z: np.ndarray, z0: float, sig: float) -> np.ndarray:
    p = np.exp(-0.5 * ((z - z0) / sig) ** 2)
    p = np.where((z >= 0.02) & (z <= 2.15), p, 0.0)
    return p / np.trapezoid(p, z)


def build_nz() -> tuple[np.ndarray, np.ndarray]:
    nz_l = np.stack([_gauss_nz(Z_GRID, z0, sig) for z0, sig, *_ in LENS_SPEC])
    nz_s = np.stack([_gauss_nz(Z_GRID, z0, sig) for z0, sig, *_ in SRC_SPEC])
    return nz_l, nz_s


def build_survey_maps() -> dict[str, np.ndarray]:
    """Build deterministic synthetic UNIONS-like footprint (~3,626 deg^2) and depth/visibility maps."""
    npix = hp.nside2npix(NSIDE)
    theta_p, phi_p = hp.pix2ang(NSIDE, np.arange(npix))
    dec_p = 90.0 - np.degrees(theta_p)
    ra_p = np.degrees(phi_p)
    gal = SkyCoord(ra=ra_p * u.deg, dec=dec_p * u.deg, frame="icrs").galactic

    mask_bin = ((dec_p > 35.0) & (np.abs(gal.b.deg) > 28.0) & (ra_p > 100.0) & (ra_p < 275.0)).astype(np.float64)
    rng = np.random.default_rng(7)
    in_idx = np.flatnonzero(mask_bin > 0)
    for hc, hr in zip(rng.choice(in_idx, size=180, replace=False), rng.uniform(0.25, 0.90, size=180)):
        mask_bin[hp.query_disc(NSIDE, hp.pix2vec(NSIDE, int(hc)), np.radians(hr))] = 0.0

    # Spatially varying 5-sigma r-band depth: Galactic-latitude gradient + correlated weather/tiling modes
    ell_d = np.arange(129, dtype=float)
    cl_d = 1.0 / (1.0 + (ell_d / 18.0) ** 3.0)
    cl_d[:2] = 0.0
    rng_w = np.random.default_rng(12345)
    # Deterministic synalm via numpy Generator
    n_alm = hp.Alm.getsize(128)
    ell_a, m_a = hp.Alm.getlm(128)
    re = rng_w.normal(size=n_alm)
    im = rng_w.normal(size=n_alm)
    alm_w = np.where(m_a == 0, re * np.sqrt(cl_d[ell_a]), (re + 1j * im) * np.sqrt(0.5 * cl_d[ell_a]))
    weather = hp.alm2map(alm_w, NSIDE, lmax=128)
    in_m = mask_bin > 0
    weather = (weather - weather[in_m].mean()) / weather[in_m].std()
    abs_b = np.abs(gal.b.deg)
    grad = (abs_b - abs_b[in_m].mean()) / abs_b[in_m].std()
    depth_r = np.clip(24.20 + 0.14 * weather + 0.10 * grad, 23.75, 24.65)

    # Lens selection emerges from local flux cut F_lim(n) ~ 10^(-0.4 (m5 - 24.2)): S_i(n) ~ 10^(s_i (m5 - 24.2))
    s_lens_maps = []
    for s_val in S_LENS_TRUE:
        raw = np.where(in_m, 10.0 ** (s_val * (depth_r - 24.20)), 0.0)
        raw = np.where(in_m, raw / raw[in_m].mean(), 0.0)
        s_lens_maps.append(raw)
    s_lens_maps = np.stack(s_lens_maps)

    # Source selection modulated by standardized depth via narcissus.observe.selection.template_selection
    t_std = np.asarray(selection.standardize_templates(jnp.asarray(depth_r[None]), jnp.asarray(mask_bin)))
    s_src_raw = np.asarray(selection.template_selection(jnp.asarray(t_std), jnp.array([0.12]), form="exponential"))
    s_src = np.where(in_m, s_src_raw / s_src_raw[in_m].mean(), 0.0)

    # Padded binary mask (~0.6 deg buffer) for pre-deflection lens sampling
    mask_pad = (hp.smoothing(mask_bin, fwhm=np.radians(0.6)) > 0.01).astype(np.float64)

    return dict(
        mask_bin=mask_bin,
        mask_pad=mask_pad,
        depth_r=depth_r,
        S_lens=s_lens_maps,
        S_src=s_src,
    )


def build_nmt_bins() -> nmt.NmtBin:
    return nmt.NmtBin.from_edges(BP_EDGES[:-1], BP_EDGES[1:])


def make_pk_fns():
    pk_nl = theory.make_cloelib_pk(z_max=2.5, nonlinear_model="mead2020", matter_type="total")
    pk_lin = theory.make_cloelib_pk(z_max=2.5, nonlinear_model="linear", matter_type="total")
    return pk_nl, pk_lin


def _ws_key(mask_a: str, spin_a: int, mask_b: str, spin_b: int) -> str:
    return f"ws_{mask_a}_s{spin_a}__{mask_b}_s{spin_b}.fits"


def _tracer_mask_name(idx: int, *, badmask: bool = False) -> str:
    if idx < N_LENS:
        return "bin" if badmask else f"l{idx}"
    return "src"


def _tracer_spin(idx: int) -> int:
    return 0 if idx < N_LENS else 2


# ---------------------------------------------------------------------------
# Subcommand: setup
# ---------------------------------------------------------------------------


def cmd_setup() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    cosmo = theory.Cosmology(**FID_COSMO)
    pk_nl, pk_lin = make_pk_fns()
    nz_lens, nz_src = build_nz()
    maps = build_survey_maps()
    area_deg2 = float(maps["mask_bin"].sum() * hp.nside2pixarea(NSIDE, degrees=True))
    fsky = float(maps["mask_bin"].mean())
    in_m = maps["mask_bin"] > 0
    print(
        f"Survey footprint: {area_deg2:.1f} deg^2 (f_sky={fsky:.4f}), "
        f"depth_r rms={maps['depth_r'][in_m].std():.3f} mag, "
        f"S_lens rms={[round(float(m[in_m].std()), 3) for m in maps['S_lens']]}, "
        f"S_src rms={maps['S_src'][in_m].std():.3f}",
        flush=True,
    )

    # 1. Shell discretization comparison (linear vs tophat, dx = 100, 80, 60 Mpc)
    tracers_fid = [
        spectra.NumberCounts(Z_GRID, nz_lens, bias=B_LENS_TRUE, magnification_slope=S_LENS_TRUE),
        spectra.WeakLensing(Z_GRID, nz_src, a1=A_IA_TRUE, eta1=ETA_IA_TRUE, z_pivot=Z_PIVOT_IA),
    ]
    cl_cont = np.asarray(spectra.angular_cls(cosmo, tracers_fid, ELLS, pk_nl, pk_lin_fn=pk_lin, ell_limber=ELL_LIMBER))

    disc_rows = []
    for kind in ("linear", "tophat"):
        for dx in (100.0, 80.0, 60.0):
            zb_t = theory.distance_grid(cosmo, 0.0, Z_MAX_SHELLS, dx=dx)
            sh_t = theory.linear_windows(zb_t) if kind == "linear" else theory.tophat_windows(zb_t)
            cls_t = np.asarray(theory.shell_cls_from_pk(cosmo, sh_t, LMAX, pk_nl, ell_limber=ELL_LIMBER))
            z_eff_t = np.array([s.zeff for s in sh_t])
            w_l_t = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in sh_t])
            chi_t = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_eff_t))) / (theory.C_KMS / (100.0 * cosmo.h))
            h_t = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_eff_t)))
            chi_z = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(Z_GRID))) / (theory.C_KMS / (100.0 * cosmo.h))
            p_l_t = np.asarray(theory.partition_nz(Z_GRID, nz_lens, sh_t, method="restrict", normalize=True).T)
            p_s_t = np.asarray(theory.partition_nz(Z_GRID, nz_src, sh_t, method="restrict", normalize=True).T)
            wb_s = np.asarray(lensing.born_source_weights(nz_src * DZ_GRID, z_eff_t, w_l_t, chi_t, h_t, cosmo.omega_m, chi_sources=chi_z, quadrature=True))
            wb_l = np.asarray(lensing.born_source_weights(nz_lens * DZ_GRID, z_eff_t, w_l_t, chi_t, h_t, cosmo.omega_m, chi_sources=chi_z, quadrature=True))
            c1_t = np.asarray(alignments.nla_amplitude(cosmo, jnp.asarray(z_eff_t), a_ia=A_IA_TRUE, eta=ETA_IA_TRUE, z_pivot=Z_PIVOT_IA))
            W_g = B_LENS_TRUE[:, None] * p_l_t + (5.0 * S_LENS_TRUE - 2.0)[:, None] * wb_l
            W_k = wb_s + p_s_t * c1_t[None, :]
            W_all = np.vstack([W_g, W_k])
            cl_sh = np.einsum("ai,bj,ijl->abl", W_all, W_all, cls_t)
            fl = np.where(ELLS >= 2, np.sqrt(np.maximum((ELLS + 2.0) * (ELLS - 1.0), 0.0) / np.maximum(ELLS * (ELLS + 1.0), 1.0)), 0.0)
            sc = np.ones((N_TRACERS, LMAX + 1))
            sc[N_LENS:] = fl[None, :]
            cl_sh = cl_sh * sc[:, None, :] * sc[None, :, :]
            sl_g = slice(50, 380)
            sl_e = slice(50, 1250)
            row = dict(
                window=kind,
                dx_mpc=dx,
                n_shells=len(sh_t),
                gg_ratio=[float(np.mean(cl_sh[i, i, sl_g] / cl_cont[i, i, sl_g])) for i in range(N_LENS)],
                gE_ratio=[float(np.mean(cl_sh[i, N_LENS + 3, sl_g] / cl_cont[i, N_LENS + 3, sl_g])) for i in range(N_LENS)],
                EE_ratio=[float(np.mean(cl_sh[N_LENS + i, N_LENS + i, sl_e] / cl_cont[N_LENS + i, N_LENS + i, sl_e])) for i in range(N_SRC)],
            )
            disc_rows.append(row)
            print(f"  disc {kind:6s} dx={dx:5.1f} (S={len(sh_t):2d}): gg={[round(x,4) for x in row['gg_ratio']]} EE={[round(x,4) for x in row['EE_ratio']]}", flush=True)
            if kind == "tophat" and dx == SHELL_DX_MPC:
                zb_fid, shells_fid, cls_s_fid = zb_t, sh_t, cls_t

    # 2. Solve Gaussian shell spectra for the fiducial 60-Mpc top-hat shells
    t0 = time.perf_counter()
    gls = lognormal.solve_gaussian_spectra(
        jnp.asarray(cls_s_fid), shifts=1.0, ncorr=NCORR, ncorr_full_below_ell=NCORR_FULL_BELOW, nthreads=NTHREADS
    )
    gls_pd, pd_fac = lognormal.ensure_positive_definite(gls)
    dt_solve = time.perf_counter() - t0
    min_pd_fac = float(np.min(pd_fac))
    print(f"Solved gls (S={len(shells_fid)}, lmax={LMAX}) in {dt_solve:.1f}s, min_pd_fac={min_pd_fac:.6f}", flush=True)

    # Save setup arrays
    np.savez(
        DATA_DIR / "setup.npz",
        zb=zb_fid,
        cls_s=cls_s_fid,
        gls=np.asarray(gls_pd),
        pd_fac=np.asarray(pd_fac),
        cl_cont=cl_cont,
        nz_lens=nz_lens,
        nz_src=nz_src,
        **maps,
    )
    (RESULTS_DIR / "shell_discretization.json").write_text(json.dumps(dict(rows=disc_rows, fiducial_min_pd_fac=min_pd_fac), indent=2))

    # 3. Precompute NaMaster smooth-mask workspaces & exact bandpower window matrices
    t0 = time.perf_counter()
    b_nmt = build_nmt_bins()
    mask_dict = {
        "l0": maps["S_lens"][0],
        "l1": maps["S_lens"][1],
        "l2": maps["S_lens"][2],
        "src": maps["S_src"],
        "bin": maps["mask_bin"],
    }
    fields = {
        (name, spin): nmt.NmtField(m, None, spin=spin, lmax=LMAX, lmax_mask=LMAX)
        for name, m in mask_dict.items()
        for spin in ([0] if name != "src" else [2])
    }

    workspaces = {}
    needed_ws = set()
    for a, b in PAIRS_ALL:
        needed_ws.add((_tracer_mask_name(a), _tracer_spin(a), _tracer_mask_name(b), _tracer_spin(b)))
        needed_ws.add((_tracer_mask_name(a, badmask=True), _tracer_spin(a), _tracer_mask_name(b, badmask=True), _tracer_spin(b)))

    for ma, sa, mb, sb in sorted(needed_ws):
        fn = WS_DIR / _ws_key(ma, sa, mb, sb)
        w = nmt.NmtWorkspace.from_fields(fields[(ma, sa)], fields[(mb, sb)], b_nmt)
        w.write_to(str(fn))
        workspaces[(ma, sa, mb, sb)] = w
    print(f"Built {len(workspaces)} NaMaster workspaces in {time.perf_counter()-t0:.1f}s", flush=True)

    # Extract compact bandpower window matrices for all 28 pairs (fiducial & badmask)
    bpw_fid = np.zeros((len(PAIRS_ALL), N_BP, LMAX + 1), dtype=np.float64)
    bpw_bad = np.zeros((len(PAIRS_ALL), N_BP, LMAX + 1), dtype=np.float64)
    for k, (a, b) in enumerate(PAIRS_ALL):
        wa = workspaces[(_tracer_mask_name(a), _tracer_spin(a), _tracer_mask_name(b), _tracer_spin(b))]
        bpw_fid[k] = wa.get_bandpower_windows()[0, :, 0, :]
        wb = workspaces[(_tracer_mask_name(a, badmask=True), _tracer_spin(a), _tracer_mask_name(b, badmask=True), _tracer_spin(b))]
        bpw_bad[k] = wb.get_bandpower_windows()[0, :, 0, :]
    np.savez(
        DATA_DIR / "setup_bpw.npz",
        ell_eff=b_nmt.get_effective_ells(),
        bpw_fid=bpw_fid,
        bpw_bad=bpw_bad,
    )
    print(f"Setup (shells + gls + workspaces) done in {time.perf_counter()-t_all:.1f}s, peak RSS={_peak_rss_gb():.2f} GB", flush=True)


def cmd_covariance() -> None:
    """Compute the full 28-pair NaMaster analytic Gaussian covariance (run with OMP_NUM_THREADS=NTHREADS)."""
    t0 = time.perf_counter()
    setup = np.load(DATA_DIR / "setup.npz")
    cl_cont = setup["cl_cont"]
    mask_bin = setup["mask_bin"]
    S_lens = setup["S_lens"]
    S_src = setup["S_src"]
    area_deg2 = float(mask_bin.sum() * hp.nside2pixarea(NSIDE, degrees=True))
    fsky = float(mask_bin.mean())

    mask_dict = {"l0": S_lens[0], "l1": S_lens[1], "l2": S_lens[2], "src": S_src}
    fields = {
        (name, spin): nmt.NmtField(m, None, spin=spin, lmax=LMAX, lmax_mask=LMAX)
        for name, m in mask_dict.items()
        for spin in ([0] if name != "src" else [2])
    }
    workspaces = _load_workspaces(badmask=False)

    # Effective realized sigma_e after clipping |e| < 0.95 on N(0, 0.26^2)
    rng_sig = np.random.default_rng(0)
    e_tmp = rng_sig.normal(0.0, SIGMA_E, size=(2, 2_000_000))
    e_r = np.minimum(np.hypot(e_tmp[0], e_tmp[1]), 0.95)
    sigma_e_eff = float(np.sqrt(0.5 * np.mean(e_r**2)))

    n_eff = np.zeros(N_TRACERS, dtype=np.float64)
    for i in range(N_LENS):
        m = S_lens[i]
        n_eff[i] = (m.mean() / np.mean(m**2)) * (1.0 / (NGAL_LENS[i] * ARCMIN2_PER_SR))
    for j in range(N_SRC):
        n_eff[N_LENS + j] = (S_src.mean() / np.mean(S_src**2)) * ((sigma_e_eff**2) / (NGAL_SRC[j] * ARCMIN2_PER_SR))

    def cl_pair_for_cov(a: int, b: int) -> list[np.ndarray]:
        sa, sb = _tracer_spin(a), _tracer_spin(b)
        ma_arr = mask_dict[_tracer_mask_name(a)]
        mb_arr = mask_dict[_tracer_mask_name(b)]
        w_ab = workspaces[(_tracer_mask_name(a), sa, _tracer_mask_name(b), sb)] if a <= b else workspaces[(_tracer_mask_name(b), sb, _tracer_mask_name(a), sa)]
        mean_prod = float(np.mean(ma_arr * mb_arr))
        cl_sig = cl_cont[a, b]
        nl = n_eff[a] if a == b else 0.0
        if sa == 0 and sb == 0:
            c_inka = w_ab.couple_cell([cl_sig]) / mean_prod
            c_inka[0] += nl
            return c_inka
        if (sa == 0 and sb == 2) or (sa == 2 and sb == 0):
            return w_ab.couple_cell([cl_sig, np.zeros_like(cl_sig)]) / mean_prod
        c_inka = w_ab.couple_cell([cl_sig, np.zeros_like(cl_sig), np.zeros_like(cl_sig), np.zeros_like(cl_sig)]) / mean_prod
        c_inka[0] += nl
        c_inka[3] += nl
        return c_inka

    # Reuse symmetric covariance workspaces (ma1, ma2, mb1, mb2) via canonical key
    cw_cache: dict[tuple[str, str, str, str], nmt.NmtCovarianceWorkspace] = {}
    cov_full = np.zeros((len(PAIRS_ALL), N_BP, len(PAIRS_ALL), N_BP), dtype=np.float64)
    n_pairs = len(PAIRS_ALL)
    for p1 in range(n_pairs):
        a1, a2 = PAIRS_ALL[p1]
        ma1, ma2 = _tracer_mask_name(a1), _tracer_mask_name(a2)
        sa1, sa2 = _tracer_spin(a1), _tracer_spin(a2)
        wa = workspaces[(ma1, sa1, ma2, sa2)]
        na = (2 if sa1 else 1) * (2 if sa2 else 1)
        for p2 in range(p1, n_pairs):
            b1, b2 = PAIRS_ALL[p2]
            mb1, mb2 = _tracer_mask_name(b1), _tracer_mask_name(b2)
            sb1, sb2 = _tracer_spin(b1), _tracer_spin(b2)
            wb = workspaces[(mb1, sb1, mb2, sb2)]
            nb = (2 if sb1 else 1) * (2 if sb2 else 1)
            ckey = (ma1, ma2, mb1, mb2)
            if ckey not in cw_cache:
                t_cw = time.perf_counter()
                cw_cache[ckey] = nmt.NmtCovarianceWorkspace.from_fields(
                    fields[(ma1, sa1)], fields[(ma2, sa2)], fields[(mb1, sb1)], fields[(mb2, sb2)],
                    all_spins=True, l_toeplitz=350, l_exact=150, dl_band=150,
                )
                print(f"  cw[{len(cw_cache)}] {ckey}: {time.perf_counter()-t_cw:.2f}s", flush=True)
            cw = cw_cache[ckey]
            c_blk = cw.gaussian_covariance(
                cl_pair_for_cov(a1, b1),
                cl_pair_for_cov(a1, b2),
                cl_pair_for_cov(a2, b1),
                cl_pair_for_cov(a2, b2),
                wa=wa, wb=wb, spins=[sa1, sa2, sb1, sb2],
            ).reshape(N_BP, na, N_BP, nb)
            blk = c_blk[:, 0, :, 0]
            cov_full[p1, :, p2, :] = blk
            cov_full[p2, :, p1, :] = blk.T

    cov_mat = 0.5 * (cov_full.reshape(n_pairs * N_BP, n_pairs * N_BP) + cov_full.reshape(n_pairs * N_BP, n_pairs * N_BP).T)
    eigs = np.linalg.eigvalsh(cov_mat)
    print(
        f"Computed {len(cw_cache)} cov workspaces & ({cov_mat.shape[0]}x{cov_mat.shape[0]}) analytic cov in "
        f"{time.perf_counter()-t0:.1f}s (min_eig={eigs[0]:.3e}, max_eig={eigs[-1]:.3e}, RSS={_peak_rss_gb():.2f}GB)",
        flush=True,
    )
    np.savez(
        DATA_DIR / "cov_analytic.npz",
        cov_full=cov_full,
        cov_mat=cov_mat,
        n_eff=n_eff,
        sigma_e_eff=sigma_e_eff,
        area_deg2=area_deg2,
        fsky=fsky,
    )


# ---------------------------------------------------------------------------
# Subcommand: mocks
# ---------------------------------------------------------------------------


def _load_workspaces(badmask: bool = False) -> dict[tuple[str, int, str, int], nmt.NmtWorkspace]:
    out = {}
    for a, b in PAIRS_ALL:
        key = (_tracer_mask_name(a, badmask=badmask), _tracer_spin(a), _tracer_mask_name(b, badmask=badmask), _tracer_spin(b))
        if key not in out:
            out[key] = nmt.NmtWorkspace.from_file(str(WS_DIR / _ws_key(*key)))
    return out


def cmd_mocks(start: int, count: int, *, run_pershell_ablation: bool = True) -> None:
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    setup = np.load(DATA_DIR / "setup.npz")
    zb = setup["zb"]
    gls = jnp.asarray(setup["gls"])
    nz_lens = setup["nz_lens"]
    nz_src = setup["nz_src"]
    mask_bin = setup["mask_bin"]
    mask_pad = setup["mask_pad"]
    S_lens = setup["S_lens"]
    S_src = setup["S_src"]

    cosmo = theory.Cosmology(**FID_COSMO)
    shells = theory.tophat_windows(zb)
    S = len(shells)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)

    # Precompute Born lensing weights & NLA amplitudes (fixed at fiducial cosmology)
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens_s = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi_s = theory.distance_and_hubble(cosmo, z_eff)[0]
    h_s = theory.hubble_e(cosmo, z_eff)
    chi_z = theory.comoving_distance(cosmo, jnp.asarray(Z_GRID)) / (theory.C_KMS / (100.0 * cosmo.h))

    w_shell_born = np.asarray(lensing.born_weights(chi_s, z_eff, w_lens_s, chi_s, h_s, cosmo.omega_m, quadrature=True))
    w_src_born = np.asarray(
        lensing.born_source_weights(jnp.asarray(nz_src * DZ_GRID), z_eff, w_lens_s, chi_s, h_s, cosmo.omega_m, chi_sources=chi_z, quadrature=True)
    )
    p_src = theory.partition_nz(Z_GRID, nz_src, shells, method="restrict", normalize=True).T
    c1_s = alignments.nla_amplitude(cosmo, z_eff, a_ia=A_IA_TRUE, eta=ETA_IA_TRUE, z_pivot=Z_PIVOT_IA)

    ws_fid = _load_workspaces(badmask=False)
    ws_bad = _load_workspaces(badmask=True)
    in_m = mask_bin > 0
    # Build tight 0.15-deg padded local boost maps for exact per-galaxy magnification flux cuts:
    # pre-cut galaxies are drawn at rate ngal * boost_local(beta) with F_min = boost_local(beta)^(-1/alpha),
    # where boost_local(beta) >= 1.6 * max_{|theta - beta| <= 0.15 deg} S_lens(theta) > S_lens(theta) * mu(theta)^alpha.
    # This cancels boost_local identically after the flux cut while drawing ~3.5x fewer pre-cut galaxies than a global cap.
    def _dilate_max(m_arr: np.ndarray, steps: int = 3) -> np.ndarray:
        cur = m_arr.copy()
        npix_loc = cur.size
        pix_all = np.arange(npix_loc, dtype=np.int64)
        nbrs = hp.get_all_neighbours(NSIDE, pix_all)  # (8, npix)
        valid_n = nbrs >= 0
        nbrs_safe = np.where(valid_n, nbrs, 0)
        for _ in range(steps):
            cand = np.where(valid_n, cur[nbrs_safe], 0.0)
            cur = np.maximum(cur, cand.max(axis=0))
        return cur

    # 3 pixel-neighbour rings at nside=1024 (~3.44' pixels) gives ~10' buffer (>5x max weak-lensing deflection)
    boost_maps = [1.8 * _dilate_max(S_lens[i], steps=3) for i in range(N_LENS)]
    f_lim_maps = []
    for i in range(N_LENS):
        alpha_i = 2.5 * S_LENS_TRUE[i]
        fl = np.where(in_m, np.where(in_m, S_lens[i], 1.0) ** (-1.0 / alpha_i), np.inf)
        f_lim_maps.append(fl)

    # Dummy zero-map for fast source sampling (bias=0.0 ignores delta values!)
    zeros_1 = np.zeros((1, hp.nside2npix(NSIDE)), dtype=np.float32)

    for m in range(start, start + count):
        out_path = MOCK_DIR / f"mock_{m:03d}.npz"
        if out_path.exists():
            print(f"Mock {m:03d}: already exists, skipping", flush=True)
            continue
        t_mock0 = time.perf_counter()

        # 1. Correlated lognormal matter shells on GL (1.25x) -> exact 1-pass delta_alm -> Born + NLA IA
        t0 = time.perf_counter()
        key_m = jax.random.key(10_000 + m)
        latents = lognormal.white_noise_latents(key_m, LMAX, shape=(S,), generator="threefry")
        alms_g = lognormal.correlate_latents(gls, latents, lmax=LMAX, ncorr=NCORR, ncorr_full_below_ell=NCORR_FULL_BELOW)
        deltas_gl = np.asarray(
            lognormal.gaussian_alms_to_lognormal_shells(
                alms_g.astype(jnp.complex64), variances.astype(jnp.float32),
                lmax=LMAX, grid="GL", gl_oversample=GL_OVERSAMPLE, nthreads=NTHREADS,
            )
        )
        delta_alm = np.stack([
            np.asarray(sht.map2alm_gl(jnp.asarray(d, dtype=jnp.float64), LMAX, nthreads=NTHREADS))
            for d in deltas_gl
        ])
        del deltas_gl, alms_g, latents

        kappa_shell_alm = w_shell_born @ delta_alm  # (S, nalm)
        kappa_src_alm = jnp.asarray(w_src_born @ delta_alm)  # (N_SRC, nalm)
        shear_src_alm = jnp.stack([lensing.kappa_alm_to_shear_alm(k, lmax=LMAX) for k in kappa_src_alm])
        ia_src_alm = alignments.intrinsic_shear_alm(jnp.asarray(delta_alm), c1_s, weights=p_src)
        t_fields = time.perf_counter() - t0

        # 2. Sample 3 discrete tomographic lens catalogues (projected shells -> exact sub-pixel -> lens_galaxies -> depth flux cut)
        t0 = time.perf_counter()
        lens_cats = []
        n_lens_counts = []
        for i in range(N_LENS):
            alpha_i = 2.5 * S_LENS_TRUE[i]
            a_bin, bin_win = clustering.project_shells(delta_alm, shells, Z_GRID, nz_lens[i])
            d_bin = np.asarray(sht.alm2map(jnp.asarray(a_bin[0]), NSIDE, lmax=LMAX, nthreads=NTHREADS))[None]
            cat_pre = clustering.sample_galaxies(
                d_bin, bin_win, Z_GRID, nz_lens[i], ngal=float(NGAL_LENS[i]),
                key=jax.random.key(100_000 + 10 * m + i),
                bias=float(B_LENS_TRUE[i]), visibility=boost_maps[i], delta_alm=a_bin, nthreads=NTHREADS,
            )
            pix_pre = hp.ang2pix(NSIDE, np.radians(90.0 - cat_pre.dec), np.radians(cat_pre.ra))
            b_pre = boost_maps[i][pix_pre]
            lensed = clustering.lens_galaxies(cat_pre.ra, cat_pre.dec, cat_pre.z, kappa_shell_alm, shells, n_iter=1, nthreads=NTHREADS)
            rng_f = np.random.default_rng(200_000 + 10 * m + i)
            u_f = rng_f.uniform(1e-12, 1.0, size=len(cat_pre.ra))
            f_true = (b_pre ** (-1.0 / alpha_i)) * (u_f ** (-1.0 / alpha_i))
            pix_obs = hp.ang2pix(NSIDE, np.radians(90.0 - lensed.dec), np.radians(lensed.ra))
            keep = (mask_bin[pix_obs] > 0) & (f_true * lensed.magnification > f_lim_maps[i][pix_obs])
            ra_obs, dec_obs = lensed.ra[keep], lensed.dec[keep]
            lens_cats.append((ra_obs, dec_obs))
            n_lens_counts.append(int(ra_obs.size))
            del cat_pre, lensed, d_bin, a_bin, pix_pre, b_pre
        t_lenses = time.perf_counter() - t0

        # Optional per-shell linear-bias ablation on first 8 mocks (lens bin 1 without project_shells)
        cl_gg_pershell_b1 = np.full(N_BP, np.nan, dtype=np.float64)
        cl_gE_pershell_b1s2 = np.full(N_BP, np.nan, dtype=np.float64)
        if run_pershell_ablation and m < 8:
            # Synthesize only the shells overlapping lens bin 1 (z < 0.95) to HEALPix
            d_hpx = np.stack([
                np.asarray(sht.alm2map(jnp.asarray(delta_alm[s]), NSIDE, lmax=LMAX, nthreads=NTHREADS)).astype(np.float32)
                if shells[s].zeff < 0.95 else np.zeros(hp.nside2npix(NSIDE), dtype=np.float32)
                for s in range(S)
            ])
            alpha_1 = 2.5 * S_LENS_TRUE[1]
            cat_ps = clustering.sample_galaxies(
                d_hpx, shells, Z_GRID, nz_lens[1], ngal=float(NGAL_LENS[1]),
                key=jax.random.key(900_000 + m), bias=float(B_LENS_TRUE[1]),
                visibility=boost_maps[1], delta_alm=delta_alm, nthreads=NTHREADS,
            )
            del d_hpx
            pix_pre_ps = hp.ang2pix(NSIDE, np.radians(90.0 - cat_ps.dec), np.radians(cat_ps.ra))
            b_pre_ps = boost_maps[1][pix_pre_ps]
            len_ps = clustering.lens_galaxies(cat_ps.ra, cat_ps.dec, cat_ps.z, kappa_shell_alm, shells, n_iter=1, nthreads=NTHREADS)
            rng_ps = np.random.default_rng(950_000 + m)
            f_ps = (b_pre_ps ** (-1.0 / alpha_1)) * (rng_ps.uniform(1e-12, 1.0, size=len(cat_ps.ra)) ** (-1.0 / alpha_1))
            pix_ps = hp.ang2pix(NSIDE, np.radians(90.0 - len_ps.dec), np.radians(len_ps.ra))
            kp_ps = (mask_bin[pix_ps] > 0) & (f_ps * len_ps.magnification > f_lim_maps[1][pix_ps])
            f_l_ps = nmt.NmtFieldCatalogClustering(
                [len_ps.ra[kp_ps], len_ps.dec[kp_ps]], np.ones(int(kp_ps.sum())),
                None, None, lmax=LMAX, lmax_mask=LMAX, mask=S_lens[1], lonlat=True,
            )
            cl_gg_pershell_b1 = ws_fid[("l1", 0, "l1", 0)].decouple_cell(nmt.compute_coupled_cell(f_l_ps, f_l_ps))[0]
            del cat_ps, len_ps, pix_pre_ps, b_pre_ps
        else:
            f_l_ps = None

        del delta_alm, kappa_shell_alm

        # 3. Sample 4 discrete UNIONS-like source catalogues & paint reduced shear + NLA IA + shape noise
        t0 = time.perf_counter()
        nmt_src_fields = []
        n_src_counts = []
        for j in range(N_SRC):
            win_s = [theory.RadialWindow(za=jnp.asarray(Z_GRID), wa=jnp.asarray(nz_src[j]), zeff=float(np.trapezoid(Z_GRID * nz_src[j], Z_GRID)))]
            cat_s = clustering.sample_galaxies(
                zeros_1, win_s, Z_GRID, nz_src[j], ngal=float(NGAL_SRC[j]),
                key=jax.random.key(300_000 + 10 * m + j), bias=0.0, visibility=S_src, nthreads=NTHREADS,
            )
            n_g = cat_s.size
            n_src_counts.append(int(n_g))
            rng_e = np.random.default_rng(400_000 + 10 * m + j)
            e_mod = np.minimum(np.hypot(rng_e.normal(0.0, SIGMA_E, size=n_g), rng_e.normal(0.0, SIGMA_E, size=n_g)), 0.95)
            g1_ia, g2_ia = alignments.intrinsic_shear_at(cat_s.ra, cat_s.dec, ia_src_alm[j], nthreads=NTHREADS)
            painted = catalog.paint_sources(
                cat_s.ra, cat_s.dec, e_mod,
                kappa_alm=kappa_src_alm[j], shear_alm=shear_src_alm[j],
                key=jax.random.key(500_000 + 10 * m + j),
                reduced_shear=True, composition="seitz_schneider",
                spin2="IAU", intrinsic_shear=(g1_ia, g2_ia), nthreads=NTHREADS,
            )
            # Sign convention: IAU (e1, e2) -> HEALPix (e1, -e2); flipping both (-e1_IAU, +e2_IAU) flips E -> -E
            # so NaMaster matches CCL/spectra's positive C_ell^{gE} convention.
            nbar_sr = NGAL_SRC[j] * ARCMIN2_PER_SR
            f_s = nmt.NmtFieldCatalog(
                [painted.ra, painted.dec],
                np.full(n_g, 1.0 / nbar_sr, dtype=np.float64),
                [-np.asarray(painted.e1, dtype=np.float64), np.asarray(painted.e2, dtype=np.float64)],
                lmax=LMAX, lmax_mask=LMAX, spin=2, lonlat=True,
            )
            nmt_src_fields.append(f_s)
            del cat_s, painted, e_mod, g1_ia, g2_ia
        t_sources = time.perf_counter() - t0

        if f_l_ps is not None:
            cl_gE_pershell_b1s2 = ws_fid[("l1", 0, "src", 2)].decouple_cell(nmt.compute_coupled_cell(f_l_ps, nmt_src_fields[2]))[0]
            del f_l_ps

        # 4. External NaMaster measurement for all 28 pairs (fiducial + wrong-mask control)
        t0 = time.perf_counter()
        nmt_lens_fid = [
            nmt.NmtFieldCatalogClustering(
                [ra_l, dec_l], np.ones(len(ra_l), dtype=np.float64),
                None, None, lmax=LMAX, lmax_mask=LMAX, mask=S_lens[i], lonlat=True,
            )
            for i, (ra_l, dec_l) in enumerate(lens_cats)
        ]
        nmt_lens_bad = [
            nmt.NmtFieldCatalogClustering(
                [ra_l, dec_l], np.ones(len(ra_l), dtype=np.float64),
                None, None, lmax=LMAX, lmax_mask=LMAX, mask=mask_bin, lonlat=True,
            )
            for ra_l, dec_l in lens_cats
        ]
        all_fid = nmt_lens_fid + nmt_src_fields
        all_bad = nmt_lens_bad + nmt_src_fields

        cl_fid = np.zeros((len(PAIRS_ALL), N_BP), dtype=np.float64)
        cl_null = np.zeros((len(PAIRS_ALL), N_BP), dtype=np.float64)  # gB for gE pairs, BB for EE pairs
        cl_bad = np.zeros((len(PAIRS_ALL), N_BP), dtype=np.float64)

        for k, (a, b) in enumerate(PAIRS_ALL):
            sa, sb = _tracer_spin(a), _tracer_spin(b)
            wf = ws_fid[(_tracer_mask_name(a), sa, _tracer_mask_name(b), sb)]
            dec_f = wf.decouple_cell(nmt.compute_coupled_cell(all_fid[a], all_fid[b]))
            cl_fid[k] = dec_f[0]
            if sa == 0 and sb == 2:
                cl_null[k] = dec_f[1]  # gB
            elif sa == 2 and sb == 2:
                cl_null[k] = dec_f[3]  # BB

            if a < N_LENS:
                wb = ws_bad[(_tracer_mask_name(a, badmask=True), sa, _tracer_mask_name(b, badmask=True), sb)]
                cl_bad[k] = wb.decouple_cell(nmt.compute_coupled_cell(all_bad[a], all_bad[b]))[0]
            else:
                cl_bad[k] = cl_fid[k]
        t_measure = time.perf_counter() - t0
        t_total = time.perf_counter() - t_mock0

        np.savez(
            out_path,
            cl_fid=cl_fid,
            cl_null=cl_null,
            cl_bad=cl_bad,
            cl_gg_pershell_b1=cl_gg_pershell_b1,
            cl_gE_pershell_b1s2=cl_gE_pershell_b1s2,
            n_lens=np.array(n_lens_counts, dtype=np.int64),
            n_src=np.array(n_src_counts, dtype=np.int64),
            timing=np.array([t_fields, t_lenses, t_sources, t_measure, t_total], dtype=np.float64),
            peak_rss_gb=np.array(_peak_rss_gb(), dtype=np.float64),
        )
        print(
            f"Mock {m:03d}: fields={t_fields:.1f}s lenses={t_lenses:.1f}s ({sum(n_lens_counts)/1e6:.2f}M) "
            f"sources={t_sources:.1f}s ({sum(n_src_counts)/1e6:.1f}M) nmt={t_measure:.1f}s total={t_total:.1f}s "
            f"RSS={_peak_rss_gb():.2f}GB",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Data-vector indexing and differentiable 3x2pt likelihood
# ---------------------------------------------------------------------------


def select_indices(lmax_g: int = FID_LMAX_G, lmax_e: int = FID_LMAX_E, *, include_lens_cross: bool = False) -> np.ndarray:
    """Return flat indices into the (28, N_BP) array matching scale cuts."""
    # Bandpower upper edges are BP_EDGES[1:]
    keep_g = BP_EDGES[1:] <= lmax_g
    keep_e = BP_EDGES[1:] <= lmax_e
    idx = []
    for k, (a, b) in enumerate(PAIRS_ALL):
        if a < N_LENS and b < N_LENS:
            if (not include_lens_cross) and (a != b):
                continue
            mask_bp = keep_g
        elif a < N_LENS and b >= N_LENS:
            mask_bp = keep_g
        else:
            mask_bp = keep_e
        for bp in np.flatnonzero(mask_bp):
            idx.append(k * N_BP + int(bp))
    return np.array(idx, dtype=int)


def make_theory_predictor(
    nz_lens: np.ndarray,
    nz_src: np.ndarray,
    bpw_all: np.ndarray,
    sel_idx: np.ndarray,
    *,
    with_mag: bool = True,
):
    """Build JIT-compiled differentiable theory vector theta (7,) -> d_pred (N_d,)."""
    pk_nl, pk_lin = make_pk_fns()
    z_j = jnp.asarray(Z_GRID)
    nzl_j = jnp.asarray(nz_lens)
    nzs_j = jnp.asarray(nz_src)
    s_mag = jnp.asarray(S_LENS_TRUE) if with_mag else None
    ells_j = ELLS

    pair_a = np.array([a for a, _ in PAIRS_ALL], dtype=int)
    pair_b = np.array([b for _, b in PAIRS_ALL], dtype=int)
    sel_pair = sel_idx // N_BP
    sel_bp = sel_idx % N_BP
    # Compact bandpower window matrix for selected elements: (N_d, LMAX+1) and tracer pair index (N_d,)
    bpw_sel = jnp.asarray(bpw_all[sel_pair, sel_bp, :])
    pa_sel = jnp.asarray(pair_a[sel_pair])
    pb_sel = jnp.asarray(pair_b[sel_pair])

    def predict(theta: jax.Array) -> jax.Array:
        om, s8, a_ia, eta_ia, b0, b1, b2 = theta
        c = theory.Cosmology(
            omega_m=om, omega_b=FID_COSMO["omega_b"], h=FID_COSMO["h"], n_s=FID_COSMO["n_s"],
            sigma_8=s8, A_s=None, w0=FID_COSMO["w0"], m_nu=FID_COSMO["m_nu"],
        )
        tr = [
            spectra.NumberCounts(z_j, nzl_j, bias=jnp.array([b0, b1, b2]), magnification_slope=s_mag),
            spectra.WeakLensing(z_j, nzs_j, a1=a_ia, eta1=eta_ia, z_pivot=Z_PIVOT_IA),
        ]
        cl_mat = spectra.angular_cls(c, tr, ells_j, pk_nl, pk_lin_fn=pk_lin, ell_limber=ELL_LIMBER)
        cl_sel = cl_mat[pa_sel, pb_sel, :]  # (N_d, LMAX+1)
        return jnp.sum(bpw_sel * cl_sel, axis=-1)

    return jax.jit(predict)


def make_closure_fitter(inv_cov: np.ndarray, predict_fn):
    """Build a MAP+Laplace and BlackJAX NUTS fitter for the 7-parameter 3x2pt likelihood."""
    inv_cov_np = np.asarray(inv_cov, dtype=np.float64)
    inv_cov_j = jnp.asarray(inv_cov_np)

    def neg_log_like(theta: jax.Array, d_j: jax.Array) -> jax.Array:
        r = d_j - predict_fn(theta)
        return 0.5 * jnp.dot(r, inv_cov_j @ r)

    neg_log_like_jit = jax.jit(neg_log_like)
    val_and_grad = jax.jit(jax.value_and_grad(neg_log_like, argnums=0))
    jac_fn = jax.jit(jax.jacfwd(predict_fn))

    def fit(
        data_vec: np.ndarray,
        *,
        run_nuts: bool = True,
        seed: int = 0,
        n_chains: int = 2,
        n_warmup: int = 200,
        n_draws: int = 500,
    ) -> dict:
        d_j = jnp.asarray(data_vec, dtype=jnp.float64)

        t0 = time.perf_counter()

        def obj(x):
            v, g = val_and_grad(jnp.asarray(x, dtype=jnp.float64), d_j)
            return float(v), np.asarray(g, dtype=np.float64)

        bounds = list(zip(PRIOR_LO, PRIOR_HI))
        res = minimize(
            obj,
            THETA_TRUE.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=dict(ftol=1e-12, gtol=1e-7),
        )
        theta_map = np.asarray(res.x, dtype=np.float64)
        chi2_map = 2.0 * float(res.fun)

        J_map = np.asarray(jac_fn(jnp.asarray(theta_map)))
        F_map = J_map.T @ inv_cov_np @ J_map
        cov_laplace = np.linalg.inv(0.5 * (F_map + F_map.T))
        std_laplace = np.sqrt(np.diag(cov_laplace))
        t_laplace = time.perf_counter() - t0

        out = dict(
            theta_map=theta_map,
            cov_laplace=cov_laplace,
            std_laplace=std_laplace,
            chi2_map=chi2_map,
            lbfgs_success=bool(res.success),
            t_laplace=t_laplace,
        )
        if not run_nuts:
            return out

        t0 = time.perf_counter()
        log_density_u, to_theta, to_u = unconstrain(
            lambda theta: -neg_log_like_jit(theta, d_j),
            (PRIOR_LO, PRIOR_HI),
            THETA_TRUE,
        )
        u_map = to_u(theta_map)
        # Map Laplace covariance to unconstrained logit coordinates for dense mass-matrix init.
        jac_u = np.asarray(jax.jacfwd(to_theta)(u_map))
        inv_jac_u = np.linalg.inv(jac_u)
        cov_u = inv_jac_u @ cov_laplace @ inv_jac_u.T
        cov_u = 0.5 * (cov_u + cov_u.T)

        u_chains, diag = sample(
            log_density_u,
            u_map,
            jax.random.key(700_000 + seed),
            method="nuts",
            num_warmup=n_warmup,
            num_samples=n_draws,
            num_chains=n_chains,
            is_mass_matrix_diagonal=False,
            initial_inverse_mass_matrix=jnp.asarray(cov_u),
            target_acceptance_rate=0.85,
        )
        chains = np.asarray(to_theta(u_chains))
        rhat = np.asarray(diag["rhat"])
        ess = np.asarray(diag["ess"])
        n_div_total = int(diag["divergences"])
        samples = chains.reshape(-1, len(THETA_TRUE))
        s8_draws = samples[:, 1] * np.sqrt(samples[:, 0] / 0.3)
        all_draws = np.column_stack([samples, s8_draws])
        true_ext = np.append(THETA_TRUE, S8_TRUE)

        mean_nuts = all_draws.mean(axis=0)
        std_nuts = all_draws.std(axis=0, ddof=1)
        q16, q84 = np.percentile(all_draws, [16.0, 84.0], axis=0)
        q025, q975 = np.percentile(all_draws, [2.5, 97.5], axis=0)
        in68 = (true_ext >= q16) & (true_ext <= q84)
        in95 = (true_ext >= q025) & (true_ext <= q975)
        pit = np.mean(all_draws < true_ext[None, :], axis=0)
        t_nuts = time.perf_counter() - t0

        out.update(
            mean_nuts=mean_nuts,
            std_nuts=std_nuts,
            q16=q16,
            q84=q84,
            q025=q025,
            q975=q975,
            in68=in68,
            in95=in95,
            pit=pit,
            rhat=rhat,
            ess=ess,
            n_div=n_div_total,
            t_nuts=t_nuts,
            samples_sample=all_draws[::2].astype(np.float32) if seed == 0 else np.empty((0, 8), dtype=np.float32),
        )
        return out

    return fit, val_and_grad, jac_fn


# ---------------------------------------------------------------------------
# Subcommand: fit
# ---------------------------------------------------------------------------


def cmd_fit(mode: str, start: int, count: int, *, nuts: bool = True, n_chains: int = 2, n_warmup: int = 200, n_draws: int = 500) -> None:
    out_dir = FIT_DIR / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = np.load(DATA_DIR / "setup.npz")
    bpw_d = np.load(DATA_DIR / "setup_bpw.npz")
    cov_d = np.load(DATA_DIR / "cov_analytic.npz")

    nz_lens, nz_src = setup["nz_lens"], setup["nz_src"]
    sel_idx = select_indices(FID_LMAX_G, FID_LMAX_E)
    bpw_use = bpw_d["bpw_bad"] if mode == "badmask" else bpw_d["bpw_fid"]
    with_mag = (mode != "nomag")
    predict_fn = make_theory_predictor(nz_lens, nz_src, bpw_use, sel_idx, with_mag=with_mag)

    cov_sel = cov_d["cov_mat"][np.ix_(sel_idx, sel_idx)]
    fit_fn, val_and_grad, jac_fn = make_closure_fitter(np.linalg.inv(cov_sel), predict_fn)

    # Warm up JIT once before timing mocks
    _ = val_and_grad(jnp.asarray(THETA_TRUE), jnp.zeros(len(sel_idx)))
    _ = jac_fn(jnp.asarray(THETA_TRUE)).block_until_ready()

    for m in range(start, start + count):
        md = np.load(MOCK_DIR / f"mock_{m:03d}.npz")
        cl_arr = md["cl_bad"] if mode == "badmask" else md["cl_fid"]
        d_vec = cl_arr.reshape(-1)[sel_idx]
        res = fit_fn(
            d_vec, run_nuts=nuts, seed=m,
            n_chains=n_chains, n_warmup=n_warmup, n_draws=n_draws,
        )
        np.savez(out_dir / f"fit_{m:03d}.npz", **res)
        if nuts:
            print(
                f"[{mode}] mock {m:03d}: chi2={res['chi2_map']:.1f}/{len(sel_idx)-7} "
                f"om={res['mean_nuts'][0]:.4f}+/-{res['std_nuts'][0]:.4f} "
                f"S8={res['mean_nuts'][7]:.4f}+/-{res['std_nuts'][7]:.4f} "
                f"max_rhat={res['rhat'].max():.3f} min_ess={res['ess'].min():.0f} div={res['n_div']} "
                f"t_lap={res['t_laplace']:.2f}s t_nuts={res['t_nuts']:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[{mode}] mock {m:03d}: chi2={res['chi2_map']:.1f}/{len(sel_idx)-7} "
                f"om={res['theta_map'][0]:.4f}+/-{res['std_laplace'][0]:.4f} t_lap={res['t_laplace']:.2f}s",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Subcommand: scalecuts
# ---------------------------------------------------------------------------


def cmd_scalecuts(n_mocks: int, which: str = "all") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    setup = np.load(DATA_DIR / "setup.npz")
    bpw_d = np.load(DATA_DIR / "setup_bpw.npz")
    cov_d = np.load(DATA_DIR / "cov_analytic.npz")
    nz_lens, nz_src = setup["nz_lens"], setup["nz_src"]

    mocks = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_fid"].reshape(-1) for m in range(n_mocks)])

    def eval_cut(lmax_g: int, lmax_e: int) -> dict:
        sel = select_indices(lmax_g, lmax_e)
        pred = make_theory_predictor(nz_lens, nz_src, bpw_d["bpw_fid"], sel, with_mag=True)
        cov_s = cov_d["cov_mat"][np.ix_(sel, sel)]
        fit_fn, val_and_grad, jac_fn = make_closure_fitter(np.linalg.inv(cov_s), pred)
        _ = val_and_grad(jnp.asarray(THETA_TRUE), jnp.zeros(len(sel)))
        _ = jac_fn(jnp.asarray(THETA_TRUE)).block_until_ready()

        maps_all, stds_all, chi2s = [], [], []
        for m in range(n_mocks):
            r = fit_fn(mocks[m, sel], run_nuts=False, seed=m)
            # Append derived S_8 (delta method for Laplace)
            th = r["theta_map"]
            cov_p = r["cov_laplace"]
            s8_v = float(th[1] * math.sqrt(th[0] / 0.3))
            g = np.zeros(7)
            g[0] = 0.5 * s8_v / th[0]
            g[1] = math.sqrt(th[0] / 0.3)
            s8_sig = float(math.sqrt(g @ cov_p @ g))
            maps_all.append(np.append(th, s8_v))
            stds_all.append(np.append(r["std_laplace"], s8_sig))
            chi2s.append(r["chi2_map"])

        maps_arr = np.stack(maps_all)
        stds_arr = np.stack(stds_all)
        true_ext = np.append(THETA_TRUE, S8_TRUE)
        sig_bar = stds_arr.mean(axis=0)
        bias_sig = (maps_arr.mean(axis=0) - true_ext) / sig_bar
        err_sig = (maps_arr.std(axis=0, ddof=1) / math.sqrt(n_mocks)) / sig_bar
        names_ext = PARAM_NAMES + ["S_8"]
        out = dict(
            lmax_g=lmax_g,
            lmax_e=lmax_e,
            n_data=int(len(sel)),
            mean_chi2=float(np.mean(chi2s)),
            dof=int(len(sel) - len(THETA_TRUE)),
            params={
                name: dict(
                    bias_sigma=float(bias_sig[i]),
                    err_sigma=float(err_sig[i]),
                    mean_std=float(sig_bar[i]),
                )
                for i, name in enumerate(names_ext)
            },
        )
        print(
            f"Cut (lmax_g={lmax_g:4d}, lmax_e={lmax_e:4d}, Nd={len(sel):3d}): "
            f"om={bias_sig[0]:+.2f}+/-{err_sig[0]:.2f}s  S8={bias_sig[7]:+.2f}+/-{err_sig[7]:.2f}s  "
            f"b1={bias_sig[5]:+.2f}+/-{err_sig[5]:.2f}s  chi2/dof={np.mean(chi2s)/(len(sel)-7):.3f}",
            flush=True,
        )
        return out

    sc_path = RESULTS_DIR / "scalecuts.json"
    existing = json.loads(sc_path.read_text()) if sc_path.exists() else {}
    if which in ("all", "g"):
        existing["scan_g"] = [eval_cut(lg, FID_LMAX_E) for lg in (140, 200, 280, 380, 520, 700, 950, 1250)]
        existing["n_mocks"] = n_mocks
        sc_path.write_text(json.dumps(existing, indent=2))
    if which in ("all", "e"):
        existing["scan_e"] = [eval_cut(FID_LMAX_G, le) for le in (280, 380, 520, 700, 950, 1250, LMAX + 1)]
        existing["n_mocks"] = n_mocks
        sc_path.write_text(json.dumps(existing, indent=2))


# ---------------------------------------------------------------------------
# Subcommand: summarize
# ---------------------------------------------------------------------------


def cmd_summarize(n_mocks: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    setup = np.load(DATA_DIR / "setup.npz")
    bpw_d = np.load(DATA_DIR / "setup_bpw.npz")
    cov_d = np.load(DATA_DIR / "cov_analytic.npz")
    sel_idx = select_indices(FID_LMAX_G, FID_LMAX_E)

    # Load all mocks
    cl_fid_all = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_fid"] for m in range(n_mocks)])
    cl_null_all = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_null"] for m in range(n_mocks)])
    cl_bad_all = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_bad"] for m in range(n_mocks)])
    timings = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["timing"] for m in range(n_mocks)])
    rss_mocks = np.array([float(np.load(MOCK_DIR / f"mock_{m:03d}.npz")["peak_rss_gb"]) for m in range(n_mocks)])
    n_lens_m = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["n_lens"] for m in range(n_mocks)])
    n_src_m = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["n_src"] for m in range(n_mocks)])

    # Theory fiducial bandpowers
    cl_cont = setup["cl_cont"]
    bpw_fid = bpw_d["bpw_fid"]
    th_all = np.zeros((len(PAIRS_ALL), N_BP), dtype=np.float64)
    for k, (a, b) in enumerate(PAIRS_ALL):
        th_all[k] = bpw_fid[k] @ cl_cont[a, b]

    # Covariance audit: empirical 64-mock vs NaMaster analytic Gaussian covariance
    d_sel = cl_fid_all.reshape(n_mocks, -1)[:, sel_idx]
    th_sel = th_all.reshape(-1)[sel_idx]
    cov_ana = cov_d["cov_mat"][np.ix_(sel_idx, sel_idx)]
    cov_emp = np.cov(d_sel, rowvar=False, ddof=1)
    sig_ana = np.sqrt(np.diag(cov_ana))
    sig_emp = np.sqrt(np.diag(cov_emp))
    sig_ratio = sig_emp / sig_ana

    # Per-probe sigma ratios
    sel_pair = sel_idx // N_BP
    sel_bp = sel_idx % N_BP
    is_gg = np.array([PAIRS_ALL[p][0] < N_LENS and PAIRS_ALL[p][1] < N_LENS for p in sel_pair])
    is_ge = np.array([PAIRS_ALL[p][0] < N_LENS and PAIRS_ALL[p][1] >= N_LENS for p in sel_pair])
    is_ee = np.array([PAIRS_ALL[p][0] >= N_LENS and PAIRS_ALL[p][1] >= N_LENS for p in sel_pair])

    inv_cov_ana = np.linalg.inv(cov_ana)
    diff = d_sel - th_sel[None, :]
    chi2_fid_mocks = np.einsum("mi,ij,mj->m", diff, inv_cov_ana, diff)
    dof_data = len(sel_idx)
    mean_diff = diff.mean(axis=0)
    # Ensemble mean chi2 (multiplied by n_mocks) against theory
    chi2_mean = float(n_mocks * (mean_diff @ inv_cov_ana @ mean_diff))
    pte_mean = float(chi2_dist.sf(chi2_mean, dof_data))

    # Null tests (gB and BB, plus BB minus NaMaster's predicted ell < 30 E-to-B bandpower-window leakage)
    gb_vals = cl_null_all[:, len(PAIRS_GG_ALL) : len(PAIRS_GG_ALL) + len(PAIRS_GE), :6]
    bb_vals = cl_null_all[:, len(PAIRS_GG_ALL) + len(PAIRS_GE) :, :10]
    gb_z = gb_vals.mean(axis=0) / (gb_vals.std(axis=0, ddof=1) / math.sqrt(n_mocks))
    bb_z = bb_vals.mean(axis=0) / (bb_vals.std(axis=0, ddof=1) / math.sqrt(n_mocks))
    gb_chi2 = float(np.sum(gb_z**2))
    bb_chi2 = float(np.sum(bb_z**2))

    # Predict exact E-to-B leakage into BB bandpowers from modes outside NmtBin (ell < 30)
    w_ss = nmt.NmtWorkspace.from_file(str(WS_DIR / _ws_key("src", 2, "src", 2)))
    bpw_bb_from_ee = w_ss.get_bandpower_windows()[3, :10, 0, :]  # (10, LMAX+1)
    bb_leak = np.stack([bpw_bb_from_ee @ cl_cont[a, b] for a, b in PAIRS_EE])  # (10, 10)
    bb_res_z = (bb_vals.mean(axis=0) - bb_leak) / (bb_vals.std(axis=0, ddof=1) / math.sqrt(n_mocks))
    bb_res_chi2 = float(np.sum(bb_res_z**2))

    # Per-shell linear-bias clipping ablation (first 8 mocks)
    ps_gg = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_gg_pershell_b1"] for m in range(min(8, n_mocks))])
    ps_ge = np.stack([np.load(MOCK_DIR / f"mock_{m:03d}.npz")["cl_gE_pershell_b1s2"] for m in range(min(8, n_mocks))])
    valid_ps = np.all(np.isfinite(ps_gg), axis=1)
    ablation = {}
    if np.any(valid_ps):
        k_gg1 = PAIRS_ALL.index((1, 1))
        k_ge12 = PAIRS_ALL.index((1, N_LENS + 2))
        r_gg_ps = ps_gg[valid_ps, :6].mean(axis=0) / th_all[k_gg1, :6]
        r_gg_bp = cl_fid_all[: len(valid_ps)][valid_ps, k_gg1, :6].mean(axis=0) / th_all[k_gg1, :6]
        r_ge_ps = ps_ge[valid_ps, :6].mean(axis=0) / th_all[k_ge12, :6]
        r_ge_bp = cl_fid_all[: len(valid_ps)][valid_ps, k_ge12, :6].mean(axis=0) / th_all[k_ge12, :6]
        ablation = dict(
            n_mocks=int(valid_ps.sum()),
            gg_b1_pershell_over_th=r_gg_ps.tolist(),
            gg_b1_projected_over_th=r_gg_bp.tolist(),
            gE_b1s2_pershell_over_th=r_ge_ps.tolist(),
            gE_b1s2_projected_over_th=r_ge_bp.tolist(),
            mean_gg_pershell=float(np.mean(r_gg_ps)),
            mean_gg_projected=float(np.mean(r_gg_bp)),
            mean_gE_pershell=float(np.mean(r_ge_ps)),
            mean_gE_projected=float(np.mean(r_ge_bp)),
        )

    # Off-diagonal correlation matrix comparison (condensed summary + block arrays for plotting)
    corr_ana = cov_ana / np.outer(sig_ana, sig_ana)
    corr_emp = cov_emp / np.outer(sig_emp, sig_emp)
    offdiag_mask = ~np.eye(dof_data, dtype=bool)
    corr_rms_diff = float(np.sqrt(np.mean((corr_emp[offdiag_mask] - corr_ana[offdiag_mask]) ** 2)))
    # Expected sampling RMS of correlation matrix from N mocks is ~1/sqrt(N)
    cov_payload = dict(
        n_mocks=n_mocks,
        n_data=dof_data,
        ell_eff=bpw_d["ell_eff"].tolist(),
        sigma_ratio_median=float(np.median(sig_ratio)),
        sigma_ratio_gg=float(np.median(sig_ratio[is_gg])),
        sigma_ratio_gE=float(np.median(sig_ratio[is_ge])),
        sigma_ratio_EE=float(np.median(sig_ratio[is_ee])),
        sigma_ratio_all=sig_ratio.tolist(),
        sig_ana=sig_ana.tolist(),
        sig_emp=sig_emp.tolist(),
        sel_pair=sel_pair.tolist(),
        sel_bp=sel_bp.tolist(),
        corr_offdiag_rms_diff=corr_rms_diff,
        corr_expected_sampling_rms=float(1.0 / math.sqrt(n_mocks)),
        chi2_mocks_mean=float(chi2_fid_mocks.mean()),
        chi2_mocks_std=float(chi2_fid_mocks.std(ddof=1)),
        chi2_expected_mean=float(dof_data),
        chi2_expected_std=float(math.sqrt(2.0 * dof_data)),
        chi2_ensemble_mean=chi2_mean,
        pte_ensemble_mean=pte_mean,
        null_gB=dict(chi2=gb_chi2, dof=int(gb_z.size), pte=float(chi2_dist.sf(gb_chi2, gb_z.size))),
        null_BB=dict(chi2=bb_chi2, dof=int(bb_z.size), pte=float(chi2_dist.sf(bb_chi2, bb_z.size))),
        null_BB_minus_leakage=dict(chi2=bb_res_chi2, dof=int(bb_res_z.size), pte=float(chi2_dist.sf(bb_res_chi2, bb_res_z.size))),
        mean_cl_over_th=dict(
            gg_auto=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((i, i)), :6].mean(axis=0) / th_all[PAIRS_ALL.index((i, i)), :6])] for i in range(N_LENS)],
            gg_auto_err=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((i, i)), :6].std(axis=0, ddof=1) / math.sqrt(n_mocks) / th_all[PAIRS_ALL.index((i, i)), :6])] for i in range(N_LENS)],
            EE_auto=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((N_LENS + i, N_LENS + i)), :10].mean(axis=0) / th_all[PAIRS_ALL.index((N_LENS + i, N_LENS + i)), :10])] for i in range(N_SRC)],
            EE_auto_err=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((N_LENS + i, N_LENS + i)), :10].std(axis=0, ddof=1) / math.sqrt(n_mocks) / th_all[PAIRS_ALL.index((N_LENS + i, N_LENS + i)), :10])] for i in range(N_SRC)],
            gE_b1=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((1, N_LENS + j)), :6].mean(axis=0) / th_all[PAIRS_ALL.index((1, N_LENS + j)), :6])] for j in range(N_SRC)],
            gE_b1_err=[[float(x) for x in (cl_fid_all[:, PAIRS_ALL.index((1, N_LENS + j)), :6].std(axis=0, ddof=1) / math.sqrt(n_mocks) / th_all[PAIRS_ALL.index((1, N_LENS + j)), :6])] for j in range(N_SRC)],
            gg_badmask_auto=[[float(x) for x in (cl_bad_all[:, PAIRS_ALL.index((i, i)), :6].mean(axis=0) / th_all[PAIRS_ALL.index((i, i)), :6])] for i in range(N_LENS)],
        ),
        ablation_pershell=ablation,
    )
    (RESULTS_DIR / "covariance.json").write_text(json.dumps(cov_payload, indent=2))
    # Also save compact correlation submatrix (diagonal + sample blocks) for plotting
    np.savez(RESULTS_DIR / "cov_matrices.npz", corr_ana=corr_ana.astype(np.float32), corr_emp=corr_emp.astype(np.float32))

    # Aggregate fit modes
    names_ext = PARAM_NAMES + ["S_8"]
    true_ext = np.append(THETA_TRUE, S8_TRUE)
    fits_summary = {}
    ensemble_dump = {}

    for mode in ("fiducial", "nomag", "badmask"):
        mdir = FIT_DIR / mode
        if not mdir.exists():
            continue
        files = [mdir / f"fit_{m:03d}.npz" for m in range(n_mocks) if (mdir / f"fit_{m:03d}.npz").exists()]
        if not files:
            continue
        nm = len(files)
        ds = [np.load(f) for f in files]
        has_nuts = all("mean_nuts" in d for d in ds)

        # Laplace stats
        th_map = np.stack([d["theta_map"] for d in ds])
        std_lap = np.stack([d["std_laplace"] for d in ds])
        cov_lap = np.stack([d["cov_laplace"] for d in ds])
        s8_map = th_map[:, 1] * np.sqrt(th_map[:, 0] / 0.3)
        s8_std_lap = np.array([
            math.sqrt(
                np.array([0.5 * s8_map[i] / th_map[i, 0], math.sqrt(th_map[i, 0] / 0.3), 0, 0, 0, 0, 0])
                @ cov_lap[i]
                @ np.array([0.5 * s8_map[i] / th_map[i, 0], math.sqrt(th_map[i, 0] / 0.3), 0, 0, 0, 0, 0])
            )
            for i in range(nm)
        ])
        map_ext = np.column_stack([th_map, s8_map])
        std_lap_ext = np.column_stack([std_lap, s8_std_lap])
        t_lap = np.array([float(d["t_laplace"]) for d in ds])
        chi2_map = np.array([float(d["chi2_map"]) for d in ds])

        mode_out = dict(
            n_mocks=nm,
            chi2_map_mean=float(chi2_map.mean()),
            dof=int(dof_data - len(THETA_TRUE)),
            t_laplace_mean_s=float(t_lap.mean()),
            laplace={},
        )
        for i, name in enumerate(names_ext):
            sb = float(std_lap_ext[:, i].mean())
            bias_v = float(map_ext[:, i].mean() - true_ext[i])
            err_v = float(map_ext[:, i].std(ddof=1) / math.sqrt(nm))
            z_vals = (true_ext[i] - map_ext[:, i]) / std_lap_ext[:, i]
            mode_out["laplace"][name] = dict(
                true=float(true_ext[i]),
                mean=float(map_ext[:, i].mean()),
                mean_std=sb,
                emp_std=float(map_ext[:, i].std(ddof=1)),
                bias=bias_v,
                bias_sigma=bias_v / sb,
                err_sigma=err_v / sb,
                cov68=float(np.mean(np.abs(z_vals) <= 1.0)),
                cov95=float(np.mean(np.abs(z_vals) <= 1.959964)),
            )

        if has_nuts:
            mean_n = np.stack([d["mean_nuts"] for d in ds])
            std_n = np.stack([d["std_nuts"] for d in ds])
            in68 = np.stack([d["in68"] for d in ds])
            in95 = np.stack([d["in95"] for d in ds])
            pit = np.stack([d["pit"] for d in ds])
            rhat = np.stack([d["rhat"] for d in ds])
            ess = np.stack([d["ess"] for d in ds])
            ndiv = np.array([int(d["n_div"]) for d in ds])
            t_nuts = np.array([float(d["t_nuts"]) for d in ds])

            mode_out["t_nuts_mean_s"] = float(t_nuts.mean())
            mode_out["max_rhat"] = float(rhat.max())
            mode_out["median_rhat"] = float(np.median(rhat))
            mode_out["min_ess"] = float(ess.min())
            mode_out["median_ess"] = float(np.median(ess))
            mode_out["total_divergences"] = int(ndiv.sum())
            mode_out["nuts"] = {}
            for i, name in enumerate(names_ext):
                sb = float(std_n[:, i].mean())
                bias_v = float(mean_n[:, i].mean() - true_ext[i])
                err_v = float(mean_n[:, i].std(ddof=1) / math.sqrt(nm))
                ks = kstest(pit[:, i], "uniform")
                mode_out["nuts"][name] = dict(
                    true=float(true_ext[i]),
                    mean=float(mean_n[:, i].mean()),
                    mean_std=sb,
                    emp_std=float(mean_n[:, i].std(ddof=1)),
                    bias=bias_v,
                    bias_sigma=bias_v / sb,
                    err_sigma=err_v / sb,
                    cov68=float(in68[:, i].mean()),
                    cov95=float(in95[:, i].mean()),
                    pit_ks_stat=float(ks.statistic),
                    pit_ks_p=float(ks.pvalue),
                )
            ensemble_dump[mode] = dict(
                mean_nuts=mean_n.tolist(),
                std_nuts=std_n.tolist(),
                pit=pit.tolist(),
                in68=in68.astype(int).tolist(),
                in95=in95.astype(int).tolist(),
                map_ext=map_ext.tolist(),
                std_lap_ext=std_lap_ext.tolist(),
            )
        else:
            ensemble_dump[mode] = dict(map_ext=map_ext.tolist(), std_lap_ext=std_lap_ext.tolist())

        fits_summary[mode] = mode_out

    summary = dict(
        survey=dict(
            area_deg2=float(cov_d["area_deg2"]),
            fsky=float(cov_d["fsky"]),
            nside=NSIDE,
            lmax=LMAX,
            n_shells=int(len(setup["zb"]) - 1),
            shell_dx_mpc=SHELL_DX_MPC,
            shell_window="tophat",
            n_lens_bins=N_LENS,
            n_src_bins=N_SRC,
            mean_lens_count_per_bin=[float(x) for x in n_lens_m.mean(axis=0)],
            mean_src_count_per_bin=[float(x) for x in n_src_m.mean(axis=0)],
            fid_lmax_g=FID_LMAX_G,
            fid_lmax_e=FID_LMAX_E,
            n_data=dof_data,
            n_mocks=n_mocks,
        ),
        hardware=dict(
            host=platform.node(),
            cpus_per_task=NTHREADS,
            python=platform.python_version(),
            jax=jax.__version__,
            pymaster=nmt.__version__,
        ),
        timing_and_memory=dict(
            mock_fields_s=float(timings[:, 0].mean()),
            mock_lenses_s=float(timings[:, 1].mean()),
            mock_sources_s=float(timings[:, 2].mean()),
            mock_measure_s=float(timings[:, 3].mean()),
            mock_total_s=float(timings[:, 4].mean()),
            mock_peak_rss_gb=float(rss_mocks.max()),
        ),
        fits=fits_summary,
    )
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS_DIR / "ensemble_fits.json").write_text(json.dumps(ensemble_dump))

    # Print concise headline table
    print(f"\n=== CLOSURE SUMMARY ({n_mocks} mocks, {summary['survey']['area_deg2']:.0f} deg^2) ===", flush=True)
    print(f"Cov sigma ratio (emp/ana): median={cov_payload['sigma_ratio_median']:.3f} "
          f"(gg={cov_payload['sigma_ratio_gg']:.3f}, gE={cov_payload['sigma_ratio_gE']:.3f}, EE={cov_payload['sigma_ratio_EE']:.3f})", flush=True)
    print(f"Data chi2: mean={cov_payload['chi2_mocks_mean']:.1f} (exp {dof_data}), ensemble-mean PTE={pte_mean:.3f}", flush=True)
    print(f"Nulls: gB PTE={cov_payload['null_gB']['pte']:.3f}, BB PTE={cov_payload['null_BB']['pte']:.3f}", flush=True)
    for mode, md in fits_summary.items():
        key_k = "nuts" if "nuts" in md else "laplace"
        print(f"\nMode [{mode}] ({key_k}, N={md['n_mocks']}):", flush=True)
        for name in names_ext:
            r = md[key_k][name]
            extra = f" KS_p={r['pit_ks_p']:.2f}" if "pit_ks_p" in r else ""
            print(f"  {name:8s}: bias={r['bias_sigma']:+.3f} +/- {r['err_sigma']:.3f} sigma | "
                  f"cov68={r['cov68']*100:5.1f}% cov95={r['cov95']*100:5.1f}%{extra}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    sub.add_parser("covariance")

    pm = sub.add_parser("mocks")
    pm.add_argument("--start", type=int, default=0)
    pm.add_argument("--count", type=int, default=4)
    pm.add_argument("--no-ablation", action="store_true")

    pf = sub.add_parser("fit")
    pf.add_argument("--mode", choices=("fiducial", "nomag", "badmask"), default="fiducial")
    pf.add_argument("--start", type=int, default=0)
    pf.add_argument("--count", type=int, default=4)
    pf.add_argument("--laplace-only", action="store_true")
    pf.add_argument("--chains", type=int, default=2)
    pf.add_argument("--warmup", type=int, default=200)
    pf.add_argument("--draws", type=int, default=500)

    ps = sub.add_parser("scalecuts")
    ps.add_argument("--n-mocks", type=int, default=64)
    ps.add_argument("--which", choices=("all", "g", "e"), default="all")

    pz = sub.add_parser("summarize")
    pz.add_argument("--n-mocks", type=int, default=64)

    args = p.parse_args()
    if args.cmd == "setup":
        cmd_setup()
    elif args.cmd == "covariance":
        cmd_covariance()
    elif args.cmd == "mocks":
        cmd_mocks(args.start, args.count, run_pershell_ablation=not args.no_ablation)
    elif args.cmd == "fit":
        cmd_fit(
            args.mode, args.start, args.count,
            nuts=not args.laplace_only, n_chains=args.chains, n_warmup=args.warmup, n_draws=args.draws,
        )
    elif args.cmd == "scalecuts":
        cmd_scalecuts(args.n_mocks, which=args.which)
    elif args.cmd == "summarize":
        cmd_summarize(args.n_mocks)


if __name__ == "__main__":
    main()
