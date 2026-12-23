"""Validate `narcissus.cosmology.spectra` against the N5K benchmark, CCL, CAMB, and narcissus mocks.

Parts (``--part``, default all):

- ``n5k``: the LSST DESC N5K non-Limber challenge (10 lens and 5 source bins, LSST Y10),
  narcissus against the brute-force benchmark spectra, as the challenge's spurious chi^2.
- ``ccl``: a Stage-IV 6x2pt set-up (N5K redshift distributions plus redshift-space
  distortions, magnification, NLA intrinsic alignments and CMB lensing) against CCL's
  Limber spectra computed from the same tabulated power spectrum.
- ``camb``: non-Limber number counts with redshift-space distortions and magnification
  against CAMB's line-of-sight source spectra, both on CAMB's linear power spectrum.
- ``real``: w(theta), gamma_t(theta) and xi_+/-(theta) against direct sums of the series,
  and against CCL.
- ``grad``: the Jacobian of the data vector against central finite differences.
- ``physics``: baryonic feedback and the neutrino mass entering through P(k): the response
  of the data vector, by autodiff against finite differences, in units of Stage-IV errors.
- ``tatt``: TATT intrinsic alignments and one-loop galaxy bias (N5K bins; quadratic and
  third-order bias, k^2 counterterm, residual shot noise, together and one by one) against
  CCL's EulerianPTCalculator with FAST-PT, the one-loop templates against FAST-PT's, timing, and
  derivatives against finite differences.
- ``mocks``: spectra measured on narcissus lognormal mocks (number counts with bias and
  magnification, convergence of two source bins, CMB lensing) against the theory vector.

N5K inputs are read from ``$N5K_DIR`` (a clone of github.com/LSSTDESC/N5K); CCL is needed
for ``ccl``, ``real`` and ``tatt`` (with FAST-PT for ``tatt``). Numbers go to ``validation/results/spectra_validation.json``.

    sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=1:00:00 \\
        validation/slurm/run.sh python validation/validate_spectra.py --part n5k ccl camb real grad
    sbatch --account=<account> --cpus-per-task=16 --mem=64G --time=2:00:00 \\
        validation/slurm/run.sh python validation/validate_spectra.py --part mocks
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import spectra, theory

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results" / "spectra_validation.json"

N5K_COSMO = dict(omega_m=0.3156, omega_b=0.0492, h=0.6727, n_s=0.9645, A_s=2.12107e-9, sigma_8=None, w0=-1.0, m_nu=0.0)
N5K_BIAS = np.array([1.376695, 1.451179, 1.528404, 1.607983, 1.689579, 1.772899, 1.857700, 1.943754, 2.030887, 2.118943])
FSKY = 0.4
# Stage-IV CMB-lensing reconstruction noise, flat in L (roughly CMB-S4 deep), for the 6x2pt covariance
NOISE_KK = 2e-9


# ---------------------------------------------------------------------------
# N5K inputs and the challenge metric
# ---------------------------------------------------------------------------


def n5k_inputs(n5k_dir: Path | None = None) -> dict:
    """Load the N5K power spectra, redshift distributions, multipoles and benchmark."""
    d = Path(n5k_dir or os.environ["N5K_DIR"])
    pk = np.load(d / "input" / "pk.npz")
    dn = np.load(d / "input" / "dNdzs_fullwidth.npz")
    ells = np.unique(np.geomspace(2, 2000, 128).astype(int))
    bench = _n5k_matrix(d / "tests" / "benchmarks_nl_full")
    ndens = np.array([np.trapezoid(n, dn["z_cl"]) for n in dn["dNdz_cl"].T])
    sdens = np.array([np.trapezoid(n, dn["z_sh"]) for n in dn["dNdz_sh"].T])
    to_sr = (180 * 60 / np.pi) ** 2
    noise = np.concatenate([1.0 / (ndens * 40.0 / ndens.sum() * to_sr), 0.28**2 / (sdens * 27.0 / sdens.sum() * to_sr)])
    nmodes = list(ells[1:] ** 2 - ells[:-1] ** 2)
    nmodes.append((ells[-1] ** 2 / ells[-2]) ** 2 - ells[-1] ** 2)
    return dict(
        pk_nl=theory.TabulatedPowerSpectrum(pk["k"], pk["z"], pk["pk_nl"]),
        pk_lin=theory.TabulatedPowerSpectrum(pk["k"], pk["z"], pk["pk_lin"]),
        pk_table=pk,
        z_cl=dn["z_cl"], nz_cl=dn["dNdz_cl"].T, z_sh=dn["z_sh"], nz_sh=dn["dNdz_sh"].T,
        ells=ells, bench=bench, noise=noise, nmodes=FSKY * 0.5 * np.asarray(nmodes, dtype=float),
        cosmo=theory.Cosmology(**N5K_COSMO),
    )


def _n5k_matrix(prefix: Path) -> np.ndarray:
    """Benchmark spectra as a `(15, 15, n_ell)` matrix: 10 lens bins then 5 source bins."""
    gg, gs, ss = (np.load(f"{prefix}_cl{t}.npz")["cls"] for t in ("gg", "gs", "ss"))
    out = np.zeros((15, 15, gg.shape[1]))
    pairs = [(a, b) for a in range(10) for b in range(a, 10)]
    pairs += [(a, 10 + b) for a in range(10) for b in range(5)]
    pairs += [(10 + a, 10 + b) for a in range(5) for b in range(a, 5)]
    for (a, b), cl in zip(pairs, np.concatenate([gg, gs, ss])):
        out[a, b] = out[b, a] = cl
    return out


def spurious_chi2(cl: np.ndarray, ref: np.ndarray, noise: np.ndarray, nmodes: np.ndarray) -> np.ndarray:
    """Per-multipole `nmodes Tr[(dC C^-1)^2]`, the Gaussian-likelihood chi^2 of `cl - ref` (N5K's metric)."""
    cov = np.moveaxis(ref, -1, 0) + np.diag(noise)[None]
    x = np.einsum("lij,ljk->lik", np.moveaxis(cl - ref, -1, 0), np.linalg.inv(cov))
    return nmodes * np.einsum("lij,lji->l", x, x)


def _chi2_summary(per_ell: np.ndarray, ells: np.ndarray) -> dict:
    ranges = [(2, 20), (20, 100), (100, 200), (200, 500), (500, 1000), (1000, 2001)]
    out = {"total": float(per_ell.sum())}
    out.update({f"{a}-{b - 1}": float(per_ell[(ells >= a) & (ells < b)].sum()) for a, b in ranges})
    return out


def n5k_tracers(inp: dict) -> list:
    return [
        spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS),
        spectra.WeakLensing(inp["z_sh"], inp["nz_sh"]),
    ]


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


def part_n5k(store: dict) -> None:
    inp = n5k_inputs()
    tracers = n5k_tracers(inp)
    out = {}
    for ell_limber in (0, 200, 800, 2000):
        f = jax.jit(lambda c, t: spectra.angular_cls(c, t, inp["ells"], inp["pk_nl"], pk_lin_fn=inp["pk_lin"], ell_limber=ell_limber))
        cl = np.asarray(f(inp["cosmo"], tracers))
        per = spurious_chi2(cl, inp["bench"], inp["noise"], inp["nmodes"])
        rel = np.abs(cl / inp["bench"] - 1)
        auto = np.arange(15)
        out[f"ell_limber={ell_limber}"] = {
            "chi2": _chi2_summary(per, inp["ells"]),
            "max_rel_auto": float(rel[auto, auto].max()),
            "max_rel_auto_ell_ge_10": float(rel[auto, auto][:, inp["ells"] >= 10].max()),
        }
        print(f"N5K ell_limber={ell_limber}: {out[f'ell_limber={ell_limber}']}", flush=True)
    store["n5k"] = out


def _stage4_tracers(inp: dict, *, ia: float = 0.5, mag: float = 0.4, rsd: bool = True) -> list:
    return [
        spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS, magnification_slope=mag, rsd=rsd),
        spectra.WeakLensing(inp["z_sh"], inp["nz_sh"], a1=ia),
        spectra.CMBLensing(),
    ]


def _ccl_cosmology(inp: dict):
    import pyccl as ccl

    pk = inp["pk_table"]
    a = 1.0 / (1.0 + pk["z"][::-1])
    c = inp["cosmo"]
    return ccl.CosmologyCalculator(
        Omega_c=c.omega_m - c.omega_b, Omega_b=c.omega_b, h=c.h, n_s=c.n_s, A_s=c.A_s, w0=c.w0,
        pk_linear={"a": a, "k": pk["k"], "delta_matter:delta_matter": pk["pk_lin"][::-1]},
        pk_nonlin={"a": a, "k": pk["k"], "delta_matter:delta_matter": pk["pk_nl"][::-1]},
    )


def _ccl_tracers(cosmo_ccl, inp: dict, *, ia: float = 0.5, mag: float = 0.4, rsd: bool = True) -> list:
    """CCL's tracers of the 6x2pt fields, with its default kernel sampling."""
    import pyccl as ccl

    out = []
    z = inp["z_cl"]
    for n, b in zip(inp["nz_cl"], N5K_BIAS):
        out.append(ccl.NumberCountsTracer(cosmo_ccl, has_rsd=rsd, dndz=(z, n), bias=(z, np.full(z.size, b)), mag_bias=(z, np.full(z.size, mag))))
    z = inp["z_sh"]
    for n in inp["nz_sh"]:
        out.append(ccl.WeakLensingTracer(cosmo_ccl, dndz=(z, n), ia_bias=(z, np.full(z.size, ia))))
    out.append(ccl.CMBLensingTracer(cosmo_ccl, z_source=spectra.Z_CMB))
    return out


def _ccl_cls(cosmo_ccl, tracers: list, ells: np.ndarray) -> np.ndarray:
    import pyccl as ccl

    n = len(tracers)
    cl = np.zeros((n, n, ells.size))
    for i in range(n):
        for j in range(i, n):
            cl[i, j] = cl[j, i] = ccl.angular_cl(cosmo_ccl, tracers[i], tracers[j], ells, limber_integration_method="qag_quad")
    return cl


def stage4_covariance_terms(inp: dict, ells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Noise vector and mode counts for the 6x2pt set-up at integer multipoles."""
    noise = np.concatenate([inp["noise"], [NOISE_KK]])
    return noise, FSKY * (2 * ells + 1) / 2.0


def part_ccl(store: dict) -> None:
    """Limber spectra of the Stage-IV 6x2pt set-up against CCL's, from the same P(k, z) table.

    CCL's Limber form of the redshift-space-distortion term (`j_ell''` through `j_ell` and
    `j_(ell+1)`) differs from narcissus's (`j_(ell-2)`, `j_ell`, `j_(ell+2)`, each at its own
    Limber distance); both are approximations to the exact projection, which narcissus uses
    below `ell_limber`, so the comparison is made with and without the term.
    """
    inp = n5k_inputs()
    ells = np.arange(2, 2001)
    cosmo_ccl = _ccl_cosmology(inp)
    noise, nmodes = stage4_covariance_terms(inp, ells)
    blocks = {"gg": np.s_[:10, :10], "gs": np.s_[:10, 10:15], "ss": np.s_[10:15, 10:15], "gk": np.s_[:10, 15:], "sk": np.s_[10:15, 15:], "kk": np.s_[15:, 15:]}
    out = {}
    for label, rsd in [("limber_without_rsd", False), ("limber_with_rsd", True)]:
        ours = np.asarray(spectra.angular_cls(inp["cosmo"], _stage4_tracers(inp, rsd=rsd), ells, inp["pk_nl"]))
        ref = _ccl_cls(cosmo_ccl, _ccl_tracers(cosmo_ccl, inp, rsd=rsd), ells)
        per = spurious_chi2(ours, ref, noise, nmodes)
        sigma = np.sqrt(
            (np.einsum("iil,jjl->ijl", ref + np.diag(noise)[..., None], ref + np.diag(noise)[..., None]) + ref**2) / nmodes
        )
        frac = np.abs(ours - ref) / sigma
        auto = np.abs(np.diagonal(ours / ref - 1, axis1=0, axis2=1))
        out[label] = {
            "chi2": _chi2_summary(per, ells),
            "max_abs_diff_over_sigma": {name: float(frac[sl].max()) for name, sl in blocks.items()},
            "max_rel_diff_auto": float(auto.max()),
            "median_rel_diff_auto": float(np.median(auto)),
        }
        # per multipole, the largest |difference| / sigma over the pairs of each block
        print(f"CCL {label}: {out[label]}", flush=True)
    store["ccl"] = out


def part_camb(store: dict) -> None:
    """Number counts (density + RSD + magnification) and CMB lensing on CAMB's linear power."""
    import camb
    from camb.sources import GaussianSourceWindow

    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, sigma_8=None, w0=-1.0, m_nu=0.0)
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * cosmo.h, ombh2=cosmo.omega_b * cosmo.h**2, omch2=(cosmo.omega_m - cosmo.omega_b) * cosmo.h**2, mnu=0.0, omk=0.0)
    pars.InitPower.set_params(As=cosmo.A_s, ns=cosmo.n_s)
    pars.set_for_lmax(400, lens_potential_accuracy=4)
    pars.Want_CMB = False
    pars.NonLinear = camb.model.NonLinear_none
    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_redshift = True
    pars.SourceTerms.counts_lensing = True
    pars.SourceTerms.counts_velocity = False
    pars.SourceTerms.counts_radial = False
    pars.SourceTerms.counts_timedelay = False
    pars.SourceTerms.counts_ISW = False
    pars.SourceTerms.counts_potential = False
    pars.SourceTerms.limber_windows = False
    pars.SourceTerms.use_21cm_mK = False
    zc, sig, b, s = [0.3, 0.8], [0.05, 0.08], [1.4, 1.8], [0.4, 0.6]
    pars.SourceWindows = [
        GaussianSourceWindow(redshift=zz, source_type="counts", bias=bb, sigma=ss, dlog10Ndm=mm)
        for zz, bb, ss, mm in zip(zc, b, sig, s)
    ]
    pars.Accuracy.AccuracyBoost = 2.0
    pars.Accuracy.lSampleBoost = 2.0
    pars.Accuracy.lAccuracyBoost = 2.0
    pars.set_matter_power(redshifts=np.linspace(0, 4, 41)[::-1], kmax=50.0, nonlinear=False)
    res = camb.get_results(pars)
    cls = res.get_source_cls_dict(raw_cl=True)
    lmax = 300
    ells = np.arange(2, lmax + 1)
    ref = np.zeros((3, 3, ells.size))
    names = ["W1", "W2", "P"]
    for i, a in enumerate(names):
        for j, bname in enumerate(names):
            ref[i, j] = cls[f"{a}x{bname}"][2 : lmax + 1]
    kfac = (ells * (ells + 1.0)) / 2.0  # CAMB's lensing potential to convergence
    ref[2, :] *= kfac
    ref[:, 2] *= kfac

    kh, zs, p = res.get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    pk = theory.TabulatedPowerSpectrum(kh, zs, p)
    z = np.linspace(0, 2, 2001)
    nz = np.stack([np.exp(-0.5 * ((z - zz) / ss) ** 2) for zz, ss in zip(zc, sig)])
    tracers = [spectra.NumberCounts(z, nz, bias=np.array(b), magnification_slope=np.array(s), rsd=True), spectra.CMBLensing()]
    ours = np.asarray(spectra.angular_cls(cosmo, tracers, ells, pk, pk_lin_fn=pk))
    limber = np.asarray(spectra.angular_cls(cosmo, tracers, ells, pk))
    rel = ours / ref - 1
    rel_limber = limber / ref - 1
    pairs = {"g1g1": (0, 0), "g2g2": (1, 1), "g1g2": (0, 1), "g1k": (0, 2), "g2k": (1, 2), "kk": (2, 2)}
    out = {}
    for name, (i, j) in pairs.items():
        norm = np.sqrt(ref[i, i] * ref[j, j])
        out[name] = {
            "max_abs_diff_over_sqrt_auto": float(np.max(np.abs(ours[i, j] - ref[i, j]) / norm)),
            "median_rel_diff": float(np.median(np.abs(rel[i, j]))),
            "limber_max_abs_diff_over_sqrt_auto": float(np.max(np.abs(limber[i, j] - ref[i, j]) / norm)),
        }
    print(f"CAMB: {out}", flush=True)
    store["camb"] = out


def part_real(store: dict) -> None:
    """Real-space transforms against direct sums of the same series, and against CCL.

    The references are evaluated point by point at the bin centres (the narcissus bins are
    0.01% wide): `w` with scipy's Legendre polynomials, `gamma_t` with its associated
    Legendre functions, and `xi_+/-` with the flat-sky Bessel sum at `(ell + 1/2) theta`,
    which equals the curved-sky sum to O(theta^2) and is checked below one degree.
    """
    import pyccl as ccl
    from scipy.special import eval_legendre, jv, lpmv

    inp = n5k_inputs()
    lmax = 30000
    ells = np.arange(lmax + 1)
    tracers = [
        spectra.NumberCounts(inp["z_cl"], inp["nz_cl"][2:3], bias=N5K_BIAS[2]),
        spectra.WeakLensing(inp["z_sh"], inp["nz_sh"][3:4]),
    ]
    cl = np.asarray(spectra.angular_cls(inp["cosmo"], tracers, ells, inp["pk_nl"], pk_lin_fn=inp["pk_lin"]))
    theta = np.geomspace(2.5 / 60, 250 / 60, 20)  # degrees
    edges = np.sort(np.concatenate([theta * (1 - 5e-5), theta * (1 + 5e-5)]))
    rad = np.radians(theta)
    x = np.cos(rad)
    l = ells.astype(float)
    norm2 = np.where(ells >= 2, 1.0 / np.sqrt(np.maximum((l + 2) * (l + 1) * l * (l - 1), 1.0)), 0.0)
    basis = {
        "w": np.array([eval_legendre(ells, xx) for xx in x]),
        "gamma_t": np.array([norm2 * lpmv(2, ells, xx) for xx in x]),
        "xi_plus": np.array([jv(0, (l + 0.5) * t) for t in rad]),
        "xi_minus": np.array([jv(4, (l + 0.5) * t) for t in rad]),
    }
    cosmo_ccl = _ccl_cosmology(inp)
    out = {}
    for kind, (i, j), ccl_type in [("w", (0, 0), "NN"), ("gamma_t", (0, 1), "NG"), ("xi_plus", (1, 1), "GG+"), ("xi_minus", (1, 1), "GG-")]:
        ours = np.asarray(spectra.correlation(jnp.asarray(cl[i, j]), edges, kind))[::2]
        ref = basis[kind] @ ((2 * l + 1) / (4 * np.pi) * cl[i, j])
        method = "Bessel" if kind.startswith("xi") else "Legendre"
        ccl_ref = ccl.correlation(cosmo_ccl, ell=ells, C_ell=cl[i, j], theta=theta, type=ccl_type, method=method)
        sel = theta < 1.0 if kind.startswith("xi") else np.ones(theta.size, bool)
        out[kind] = {
            "reference": "flat-sky Bessel sum, theta < 1 deg" if kind.startswith("xi") else ("Legendre sum" if kind == "w" else "associated-Legendre sum"),
            "max_rel_diff": float(np.max(np.abs(ours / ref - 1)[sel])),
            "max_rel_diff_ccl": float(np.max(np.abs(ccl_ref / ref - 1)[sel])),
        }
        print(f"real {kind}: {out[kind]}", flush=True)
    store["real"] = out


def part_grad(store: dict) -> None:
    """Jacobian of a 6x2pt data vector with `cloelib` power spectra against finite differences."""
    inp = n5k_inputs()
    ells = np.unique(np.geomspace(2, 2000, 40).astype(int))
    pk = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="mead2020_feedback")
    pk_lin = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="linear")
    names = ["omega_m", "omega_b", "h", "n_s", "sigma_8", "w0", "m_nu", "log10_T_AGN", "bias_0", "magnification", "ia_amplitude", "dz_source_0"]
    x0 = np.array([0.3153, 0.0493, 0.6736, 0.9649, 0.811, -1.0, 0.06, 7.8, N5K_BIAS[0], 0.4, 0.5, 0.0])

    def model(x):
        cosmo = theory.Cosmology(omega_m=x[0], omega_b=x[1], h=x[2], n_s=x[3], sigma_8=x[4], A_s=None, w0=x[5], m_nu=x[6], log10_T_AGN=x[7])
        bias = jnp.asarray(N5K_BIAS).at[0].set(x[8])
        tracers = [
            spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=bias, magnification_slope=x[9], rsd=True),
            spectra.WeakLensing(jnp.asarray(inp["z_sh"]) + x[11], inp["nz_sh"][:1], a1=x[10]),
            spectra.WeakLensing(inp["z_sh"], inp["nz_sh"][1:], a1=x[10]),
            spectra.CMBLensing(),
        ]
        return spectra.angular_cls(cosmo, tracers, ells, pk, pk_lin_fn=pk_lin)

    f = jax.jit(model)
    jac_fn = jax.jit(jax.jacfwd(model))
    y0 = np.asarray(f(jnp.asarray(x0)))
    t0 = time.perf_counter()
    jac = np.asarray(jac_fn(jnp.asarray(x0)))
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    jac = np.asarray(jac_fn(jnp.asarray(x0)).block_until_ready())
    t_jac = time.perf_counter() - t0
    scale = np.sqrt(np.abs(np.einsum("iil,jjl->ijl", y0, y0)))
    out = {}
    for p, name in enumerate(names):
        step = 1e-4 * max(abs(x0[p]), 0.1)
        up, dn = x0.copy(), x0.copy()
        up[p] += step
        dn[p] -= step
        fd = (np.asarray(f(jnp.asarray(up))) - np.asarray(f(jnp.asarray(dn)))) / (2 * step)
        err = np.abs(jac[..., p] - fd) / (np.abs(fd).max(axis=-1, keepdims=True) + 1e-3 * scale.max(axis=-1, keepdims=True))
        out[name] = float(np.max(err))
    print(f"grad: {out}; jacobian {t_jac:.2f} s ({t_first:.1f} s with compilation)", flush=True)
    store["grad"] = {"max_rel_err": out, "n_params": len(names), "jacobian_seconds": t_jac}


def part_physics(store: dict) -> None:
    """Baryonic feedback and massive neutrinos entering through P(k): response of the data vector.

    The 3x2pt data vector of the N5K bins with `cloelib`'s HMCode-2020 feedback spectrum, at a
    fiducial cosmology; its derivative with respect to `log10_T_AGN` and the neutrino mass
    sum by `jax.jvp`, against central finite differences, and the shift of the data vector
    for a step of each parameter in units of the Stage-IV Gaussian errors.
    """
    inp = n5k_inputs()
    ells = np.unique(np.geomspace(2, 2000, 60).astype(int))
    pk = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="mead2020_feedback")
    pk_lin = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="linear")
    tracers = n5k_tracers(inp)

    def model(log_t, m_nu):
        cosmo = theory.Cosmology(sigma_8=0.811, A_s=None, m_nu=m_nu, log10_T_AGN=log_t)
        return spectra.angular_cls(cosmo, tracers, ells, pk, pk_lin_fn=pk_lin)

    f = jax.jit(model)
    x0 = {"log10_T_AGN": 7.8, "m_nu": 0.06}
    steps = {"log10_T_AGN": 0.3, "m_nu": 0.09}
    cl0 = np.asarray(f(x0["log10_T_AGN"], x0["m_nu"]))
    nmodes = FSKY * (2 * ells + 1) / 2.0 * np.gradient(ells)
    sigma = np.sqrt((np.einsum("iil,jjl->ijl", cl0 + np.diag(inp["noise"])[..., None], cl0 + np.diag(inp["noise"])[..., None]) + cl0**2) / nmodes)
    out = {}
    for p, name in enumerate(x0):
        tangent = (1.0, 0.0) if p == 0 else (0.0, 1.0)
        _, deriv = jax.jvp(lambda a, b: model(a, b), (x0["log10_T_AGN"], x0["m_nu"]), tangent)
        deriv = np.asarray(deriv)
        h = 1e-3 * (1.0 if p == 0 else 0.1)
        up = dict(x0)
        dn = dict(x0)
        up[name] += h
        dn[name] -= h
        fd = (np.asarray(f(*up.values())) - np.asarray(f(*dn.values()))) / (2 * h)
        big = dict(x0)
        big[name] += steps[name]
        shift = np.asarray(f(*big.values())) - cl0
        iu = np.triu_indices(15)
        out[name] = {
            "max_rel_err_jvp_vs_finite_difference": float(np.max(np.abs(deriv - fd)) / np.max(np.abs(fd))),
            "step": steps[name],
            "max_shift_over_sigma": float(np.max(np.abs(shift) / sigma)),
            "shift_chi2_diagonal": float(np.sum((shift / sigma)[iu] ** 2)),
            "cosmic_shear_bin5_shift_at_ell_1000": float(shift[14, 14, np.searchsorted(ells, 1000)] / cl0[14, 14, np.searchsorted(ells, 1000)]),
        }
        print(f"physics {name}: {out[name]}", flush=True)
    store["physics"] = out


# DES Y3-like TATT parameters (b_TA = 1) and quadratic biases of the N5K lens bins: b2(b1)
# from the fit of Lazeyras et al. (2016), local Lagrangian tidal and third-order bias
BIAS_TERMS = ("b2", "bs", "b3nl", "bk2", "p_shot")
TATT = dict(a1=0.7, a1delta=0.7, a2=-1.36, eta1=-1.7, eta2=-2.5, z_pivot=0.62)
N5K_B2 = 0.412 - 2.143 * N5K_BIAS + 0.929 * N5K_BIAS**2 + 0.008 * N5K_BIAS**3
N5K_BS, N5K_B3NL = (np.asarray(b) for b in spectra.coevolution_bias(N5K_BIAS))
# A k^2 counterterm of the order of a squared halo radius [Mpc^2], and a residual shot noise [Mpc^3]
BK2, P_SHOT = -2.0, 300.0
# Set-ups of the `tatt` part: (alignment model, higher-order galaxy bias)
TATT_CASES = {"nla": ("nla", False), "tatt": ("tatt", False), "bias": (None, True), "tatt_bias": ("tatt", True)}


def _tatt_tracers(inp: dict, alignments: str | None, higher_order_bias: bool, *, scale: float = 1.0, terms: Sequence[str] = BIAS_TERMS) -> list:
    """N5K lens bins (with the `terms` of the bias expansion if `higher_order_bias`) and source bins with alignments scaled by `scale`."""
    values = dict(b2=N5K_B2, bs=N5K_BS, b3nl=N5K_B3NL, bk2=BK2, p_shot=P_SHOT)
    bias = {name: values[name] for name in terms} if higher_order_bias else {}
    ia = {} if alignments is None else dict(TATT, a1=scale * TATT["a1"], a1delta=scale * TATT["a1delta"], a2=scale * TATT["a2"])
    if alignments == "nla":
        ia.update(a1delta=None, a2=None)
    return [
        spectra.NumberCounts(inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS, **bias),
        spectra.WeakLensing(inp["z_sh"], inp["nz_sh"], **ia),
    ]


def _ccl_pt_setup(inp: dict) -> dict:
    """CCL cosmology, EulerianPTCalculator (FAST-PT) and tracers of the N5K bins."""
    import pyccl as ccl

    cosmo = _ccl_cosmology(inp)
    z = np.linspace(0.0, 6.0, 601)
    ptc = ccl.nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, with_matter_1loop=True, a_arr=1.0 / (1.0 + z[::-1]), cosmo=cosmo, bk2_pk_kind="linear", sub_lowk=True)
    s1, s2 = (((1 + z) / (1 + TATT["z_pivot"])) ** TATT[eta] for eta in ("eta1", "eta2"))
    c = ccl.nl_pt.translate_IA_norm(cosmo, z=z, a1=TATT["a1"] * s1, a1delta=TATT["a1delta"] * s1, a2=TATT["a2"] * s2)
    ones = lambda zz: (zz, np.ones(zz.size))
    return dict(
        cosmo=cosmo, ptc=ptc, z=z, c1=c[0], cdelta=c[1], c2=c[2],
        lens=[ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(inp["z_cl"], n), bias=ones(inp["z_cl"])) for n in inp["nz_cl"]],
        shear=[ccl.WeakLensingTracer(cosmo, dndz=(inp["z_sh"], n)) for n in inp["nz_sh"]],
        intrinsic=[ccl.WeakLensingTracer(cosmo, dndz=(inp["z_sh"], n), has_shear=False, ia_bias=ones(inp["z_sh"]), use_A_ia=False) for n in inp["nz_sh"]],
    )


def _ccl_pt_cls(setup: dict, ells: np.ndarray, alignments: str | None, higher_order_bias: bool, terms: Sequence[str] = BIAS_TERMS) -> dict:
    """CCL's spectra of a `tatt` set-up: the `(15, 15, n_ell)` matrix and the alignment terms GI and
    II (source pairs) and gI (lens-source pairs).

    CCL takes the third-order bias in FAST-PT's normalisation, where local Lagrangian bias is
    `b3nl = b1 - 1` (Pandey et al. 2020), not narcissus's 32/315 (b1 - 1) (Saito et al. 2014): each
    code is given the published value of its own convention. CCL's `bk2` multiplies
    `k^2 P_lin / 2`. Residual shot noise is a constant P(k) given to CCL.

    CCL correlates intrinsic alignments with linearly biased galaxies only; with higher-order
    bias and alignments, the term narcissus adds, `C1` times the higher-order part of P_gm (the
    linear tidal field correlates with the bias fields as the matter does), is built here from
    CCL's own templates and returned as `"g_i_c1_bias"`.
    """
    import pyccl as ccl

    cosmo, ptc = setup["cosmo"], setup["ptc"]
    cl = lambda t1, t2, pk=None: ccl.angular_cl(cosmo, t1, t2, ells, p_of_k_a=pk, limber_integration_method="qag_quad")
    terms_on = terms if higher_order_bias else ()
    ccl_bias = dict(b2=N5K_B2, bs=N5K_BS, b3nl=N5K_BIAS - 1.0, bk2=np.full(10, 2.0 * BK2))
    galaxies = [ccl.nl_pt.PTNumberCountsTracer(b1=b1, **{n: v[i] for n, v in ccl_bias.items() if n in terms_on}) for i, b1 in enumerate(N5K_BIAS)]
    white = ccl.Pk2D(a_arr=ptc.a_s, lk_arr=np.log(ptc.k_s), pk_arr=np.full((ptc.a_s.size, ptc.k_s.size), P_SHOT), is_logp=False)
    matter = ccl.nl_pt.PTMatterTracer()
    z = setup["z"]
    if alignments is not None:
        tatt = alignments == "tatt"
        ia = ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(z, setup["c1"]), c2=(z, setup["c2"]) if tatt else None, cdelta=(z, setup["cdelta"]) if tatt else None)
        pk_ii, pk_im = ptc.get_biased_pk2d(ia, tracer2=ia), ptc.get_biased_pk2d(ia, tracer2=matter)
    out = np.zeros((15, 15, ells.size))
    out_terms = {name: np.zeros(shape + (ells.size,)) for name, shape in (("gi", (5, 5)), ("ii", (5, 5)), ("g_i", (10, 5)), ("g_i_c1_bias", (10, 5)))}
    c1 = np.interp(ptc.z_s, z, setup["c1"])[:, None]
    linear = [ccl.nl_pt.PTNumberCountsTracer(b1=b1) for b1 in N5K_BIAS]
    for a in range(10):
        for b in range(a, 10):
            out[a, b] = out[b, a] = cl(setup["lens"][a], setup["lens"][b], ptc.get_biased_pk2d(galaxies[a], tracer2=galaxies[b]))
            if "p_shot" in terms_on:
                out[a, b] += cl(setup["lens"][a], setup["lens"][b], white)
                out[b, a] = out[a, b]
        pk_gm = ptc.get_biased_pk2d(galaxies[a], tracer2=matter)
        if alignments is not None:
            pk_gi = ptc.get_biased_pk2d(galaxies[a], tracer2=ia)
        if alignments is not None and higher_order_bias:
            extra = c1 * (ptc._get_pgm(galaxies[a]) - ptc._get_pgm(linear[a]))
            pk_extra = ccl.Pk2D(a_arr=ptc.a_s, lk_arr=np.log(ptc.k_s), pk_arr=extra, is_logp=False)
        for b in range(5):
            out[a, 10 + b] = cl(setup["lens"][a], setup["shear"][b], pk_gm)
            if alignments is not None:
                out_terms["g_i"][a, b] = cl(setup["lens"][a], setup["intrinsic"][b], pk_gi)
                if higher_order_bias:
                    out_terms["g_i_c1_bias"][a, b] = cl(setup["lens"][a], setup["intrinsic"][b], pk_extra)
            out[a, 10 + b] += out_terms["g_i"][a, b] + out_terms["g_i_c1_bias"][a, b]
            out[10 + b, a] = out[a, 10 + b]
    for a in range(5):
        for b in range(a, 5):
            if alignments is not None:
                out_terms["gi"][a, b] = out_terms["gi"][b, a] = cl(setup["shear"][a], setup["intrinsic"][b], pk_im) + cl(setup["intrinsic"][a], setup["shear"][b], pk_im)
                out_terms["ii"][a, b] = out_terms["ii"][b, a] = cl(setup["intrinsic"][a], setup["intrinsic"][b], pk_ii)
            out[10 + a, 10 + b] = out[10 + b, 10 + a] = cl(setup["shear"][a], setup["shear"][b]) + out_terms["gi"][a, b] + out_terms["ii"][a, b]
    out_terms["g_i"] += out_terms["g_i_c1_bias"]
    return dict(cl=out, **out_terms)


def _alignment_terms(f) -> dict:
    """GI, II and gI of narcissus spectra `f(scale)` of alignments scaled by `scale`, which are
    polynomial in it: `C(s) = C(0) + s GI + s^2 II` for sources, `C(0) + s gI` for lens-source pairs."""
    plus, minus, zero = f(1.0), f(-1.0), f(0.0)
    odd, even = 0.5 * (plus - minus), 0.5 * (plus + minus) - zero
    return dict(cl=plus, gi=odd[10:, 10:], ii=even[10:, 10:], g_i=odd[:10, 10:])


def part_tatt(store: dict) -> None:
    """TATT alignments and one-loop galaxy bias against CCL's EulerianPTCalculator (FAST-PT 4.1).

    The N5K lens bins (linear bias, optionally with every higher-order bias term) and source bins (DES Y3-like TATT or
    NLA alignments), Limber spectra from the same P(k, z) tables at the N5K multipoles, as
    `|difference| / sigma` per block in Stage-IV Gaussian errors of the linear-bias spectra. The alignment terms GI, II
    and gI are also compared on their own, relative to the largest value of each over its
    block, in full and for their one-loop part (TATT minus NLA), and each higher-order bias term
    of the galaxy spectra likewise. Also: the one-loop templates against FAST-PT's, the time of the data vector with and without one-loop terms, and the
    derivatives of a TATT data vector with `cloelib` power spectra against finite differences.
    """
    import fastpt

    inp = n5k_inputs()
    ells = inp["ells"]
    noise, nmodes = stage4_covariance_terms(inp, ells)
    noise = noise[:15]
    blocks = {"gg": np.s_[:10, :10], "gs": np.s_[:10, 10:], "ss": np.s_[10:, 10:]}
    term_block = {"gi": "ss", "ii": "ss", "g_i": "gs"}
    out = {"parameters": dict(TATT, b2=N5K_B2.tolist(), bs=N5K_BS.tolist(), b3nl=N5K_B3NL.tolist(), bk2=BK2, p_shot=P_SHOT)}
    setup = _ccl_pt_setup(inp)

    ptc = setup["ptc"]
    k, plin0 = ptc.k_s, setup["cosmo"].linear_matter_power(ptc.k_s, 1.0)
    sigma4 = float(np.ravel(ptc.dd_bias[7])[0])
    reference = dict(
        delta_cdelta=ptc.ia_ta[0] + ptc.ia_ta[1], delta_c2=ptc.ia_mix[0] + ptc.ia_mix[1], cdelta_cdelta=ptc.ia_ta[2],
        c2_c2=ptc.ia_tt[0], cdelta_c2=ptc.ia_mix[2], cdelta_cdelta_bb=ptc.ia_ta[3], c2_c2_bb=ptc.ia_tt[1], cdelta_c2_bb=ptc.ia_mix[3],
        d1d2=ptc.dd_bias[2], d2d2=ptc.dd_bias[3] - 2 * sigma4, d1s2=ptc.dd_bias[4], d2s2=ptc.dd_bias[5] - 4 / 3 * sigma4,
        s2s2=ptc.dd_bias[6] - 8 / 9 * sigma4, sigma3=315 / 64 * ptc.dd_bias[8],
    )
    ours = {n: np.asarray(v) for n, v in spectra.one_loop_pk(k, jnp.asarray(plin0)).items()}
    out["templates_max_abs_diff_over_max"] = {n: float(np.max(np.abs(ours[n] - t)) / np.max(np.abs(t))) for n, t in reference.items()}
    # FAST-PT's sig3nl is a one-dimensional convolution whose error follows the grid spacing: also on a fine grid
    k_fine = np.geomspace(1e-5, 100.0, 4000)
    fine = fastpt.FASTPT(k_fine, to_do=["dd_bias"], low_extrap=-5, high_extrap=3, n_pad=2000)
    sig3nl = np.ravel(fine.one_loop_dd_bias_b3nl(P=setup["cosmo"].linear_matter_power(k_fine, 1.0), C_window=0.75)[8])
    sigma3 = 315 / 64 * np.interp(np.log(k), np.log(k_fine), sig3nl)
    out["templates_max_abs_diff_over_max"]["sigma3_fastpt_on_fine_grid"] = float(np.max(np.abs(ours["sigma3"] - sigma3)) / np.max(sigma3))
    print(f"tatt templates: {out['templates_max_abs_diff_over_max']}", flush=True)

    terms = {}
    for case, (alignments, higher_order_bias) in TATT_CASES.items():
        ref = _ccl_pt_cls(setup, ells, alignments, higher_order_bias)
        f = jax.jit(lambda s, a=alignments, q=higher_order_bias: spectra.angular_cls(
            inp["cosmo"], _tatt_tracers(inp, a, q, scale=s), ells, inp["pk_nl"], pk_lin_fn=inp["pk_lin"], ell_limber=0))
        ours = _alignment_terms(lambda s: np.asarray(f(s))) if alignments else dict(cl=np.asarray(f(1.0)))
        cl_ref = ref["cl"]
        if case == "nla":  # errors of the linear-bias spectra, for every case: the one-loop C^gg turns negative at high ell
            total = cl_ref + np.diag(noise)[..., None]
            sigma = np.sqrt((np.einsum("iil,jjl->ijl", total, total) + cl_ref**2) / nmodes)
        frac = np.abs(ours["cl"] - cl_ref) / sigma
        res = {"max_abs_diff_over_sigma": {name: float(frac[sl].max()) for name, sl in blocks.items()}}
        if alignments:
            for term, block in term_block.items():
                d, r = ours[term] - ref[term], ref[term]
                significant = np.abs(r) > 1e-2 * np.abs(r).max()
                res[term] = {
                    "max_abs_diff_over_block_max": float(np.abs(d).max() / np.abs(r).max()),
                    "median_rel_diff_where_above_1pc_of_max": float(np.median(np.abs(d / r)[significant])),
                    "max_abs_diff_over_sigma": float(np.max(np.abs(d) / sigma[blocks[block]])),
                }
                terms[case, term] = (ours[term], r)
        if alignments and higher_order_bias:
            omitted = np.abs(ref["g_i_c1_bias"]) / sigma[blocks["gs"]]
            res["ccl_omitted_c1_bias_term_max_over_sigma"] = float(omitted.max())
        out[case] = res
        print(f"tatt {case}: {res}", flush=True)
    out["one_loop_part_max_abs_diff_over_block_max"] = {}
    for term in term_block:
        d = (terms["tatt", term][0] - terms["nla", term][0]) - (terms["tatt", term][1] - terms["nla", term][1])
        r = terms["tatt", term][1] - terms["nla", term][1]
        out["one_loop_part_max_abs_diff_over_block_max"][term] = float(np.abs(d).max() / np.abs(r).max())
    print(f"tatt one-loop part of each alignment term: {out['one_loop_part_max_abs_diff_over_block_max']}", flush=True)

    # each higher-order bias term on its own: the change of the galaxy spectra when it is added
    # to linear bias, against CCL's (P_gg of a lens bin, P_gm of a lens-source pair)
    model = jax.jit(lambda terms: spectra.angular_cls(
        inp["cosmo"], _tatt_tracers(inp, None, bool(terms), terms=terms), ells, inp["pk_nl"], pk_lin_fn=inp["pk_lin"], ell_limber=0), static_argnums=0)
    base, base_ref = np.asarray(model(())), _ccl_pt_cls(setup, ells, None, False)["cl"]
    out["bias_terms"] = {}
    for name in BIAS_TERMS:
        ours = np.asarray(model((name,))) - base
        ref = _ccl_pt_cls(setup, ells, None, True, (name,))["cl"] - base_ref
        res = {}
        for block in ("gg", "gs")[: 1 if name == "p_shot" else 2]:
            d, r = ours[blocks[block]] - ref[blocks[block]], ref[blocks[block]]
            significant = np.abs(r) > 1e-2 * np.abs(r).max()
            res[block] = {
                "max_abs_diff_over_block_max": float(np.abs(d).max() / np.abs(r).max()),
                "median_rel_diff_where_above_1pc_of_max": float(np.median(np.abs(d / r)[significant])),
                "max_abs_diff_over_sigma": float(np.max(np.abs(d) / sigma[blocks[block]])),
                "max_term_over_sigma": float(np.max(np.abs(r) / sigma[blocks[block]])),
            }
        out["bias_terms"][name] = res
        print(f"tatt bias term {name}: {res}", flush=True)

    # time of the N5K data vector (exact projection below ell = 800) with and without the
    # one-loop terms, and of all fourteen templates
    def median_time(f, x) -> float:
        jax.block_until_ready(f(x))
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            jax.block_until_ready(f(x))
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    timing = {"one_loop_pk_all_templates": median_time(jax.jit(lambda p: spectra.one_loop_pk(k, p)), jnp.asarray(plin0))}
    for case in ("nla", "tatt", "tatt_bias"):
        timing[case] = median_time(
            jax.jit(lambda c, case=case: spectra.angular_cls(c, _tatt_tracers(inp, *TATT_CASES[case]), ells, inp["pk_nl"], pk_lin_fn=inp["pk_lin"])),
            inp["cosmo"],
        )
    out["data_vector_seconds"] = timing
    out["threads"] = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    print(f"tatt timing: {timing}", flush=True)

    # derivatives with cloelib power spectra (cosmology enters the templates through P_lin)
    pk = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="mead2020")
    pk_lin = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="linear")
    names = ["omega_m", "sigma_8", "a1", "a1delta", "a2", "eta1", "eta2", "b2_0", "bs_0", "b3nl_0", "bk2", "p_shot"]
    x0 = np.array([0.3153, 0.811, TATT["a1"], TATT["a1delta"], TATT["a2"], TATT["eta1"], TATT["eta2"], N5K_B2[0], N5K_BS[0], N5K_B3NL[0], BK2, P_SHOT])
    ell_grad = np.unique(np.geomspace(2, 2000, 40).astype(int))

    def model(x):
        cosmo = theory.Cosmology(omega_m=x[0], sigma_8=x[1], A_s=None, m_nu=0.06)
        tracers = [
            spectra.NumberCounts(
                inp["z_cl"], inp["nz_cl"], bias=N5K_BIAS, b2=jnp.asarray(N5K_B2).at[0].set(x[7]), bs=jnp.asarray(N5K_BS).at[0].set(x[8]),
                b3nl=jnp.asarray(N5K_B3NL).at[0].set(x[9]), bk2=x[10], p_shot=x[11],
            ),
            spectra.WeakLensing(inp["z_sh"], inp["nz_sh"], a1=x[2], a1delta=x[3], a2=x[4], eta1=x[5], eta2=x[6], z_pivot=TATT["z_pivot"]),
        ]
        return spectra.angular_cls(cosmo, tracers, ell_grad, pk, pk_lin_fn=pk_lin)

    f = jax.jit(model)
    jac_fn = jax.jit(jax.jacfwd(model))
    y0 = np.asarray(f(jnp.asarray(x0)))
    jac = np.asarray(jac_fn(jnp.asarray(x0)))
    t0 = time.perf_counter()
    jac_fn(jnp.asarray(x0)).block_until_ready()
    t_jac = time.perf_counter() - t0
    scale = np.sqrt(np.abs(np.einsum("iil,jjl->ijl", y0, y0)))
    errors = {}
    for p, name in enumerate(names):
        step = 1e-4 * max(abs(x0[p]), 0.1)
        up, dn = x0.copy(), x0.copy()
        up[p] += step
        dn[p] -= step
        fd = (np.asarray(f(jnp.asarray(up))) - np.asarray(f(jnp.asarray(dn)))) / (2 * step)
        err = np.abs(jac[..., p] - fd) / (np.abs(fd).max(axis=-1, keepdims=True) + 1e-3 * scale.max(axis=-1, keepdims=True))
        errors[name] = float(np.max(err))
    out["grad"] = {"max_rel_err": errors, "n_params": len(names), "jacobian_seconds": t_jac}
    print(f"tatt grad: {errors}; jacobian {t_jac:.2f} s", flush=True)
    store["tatt"] = out


def part_mocks(store: dict, *, n_real: int = 48, nside: int = 256, lmax: int = 512) -> None:
    """Closure of the theory vector on narcissus lognormal mocks."""
    from narcissus.fields import lensing, lognormal, sht

    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None, m_nu=0.06)
    pk = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="mead2020")
    pk_lin = theory.make_cloelib_pk(z_max=3.5, nonlinear_model="linear")
    zb = theory.distance_grid(cosmo, 0.0, 3.0, dx=100.0)
    shells = theory.linear_windows(zb)
    cls_shells = theory.shell_cls_from_pk(cosmo, shells, lmax, pk)

    z = np.linspace(0.0, 3.0, 3001)
    lens = np.stack([np.exp(-0.5 * ((z - zc) / 0.08) ** 2) for zc in (0.4, 0.8)])
    src = np.stack([np.exp(-0.5 * ((z - zc) / 0.3) ** 2) for zc in (0.9, 1.4)])
    bias, mag = np.array([1.5, 1.8]), 0.6

    def shell_weights(nz):
        w = np.array([[np.trapezoid(np.interp(z, s.za, s.wa, left=0, right=0) * n, z) for s in shells] for n in nz])
        return w / w.sum(axis=1, keepdims=True)

    w_lens, w_src = shell_weights(lens), shell_weights(src)
    z_eff = jnp.array([s.zeff for s in shells])
    w_l = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    d_h = theory.C_KMS / (100.0 * cosmo.h)
    chi = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)
    chi_cmb = float(theory.comoving_distance(cosmo, jnp.asarray(spectra.Z_CMB), n_quad=512)) / d_h

    ells = np.arange(lmax + 1)
    theory_tracers = [
        spectra.NumberCounts(z, lens, bias=bias, magnification_slope=mag),
        spectra.WeakLensing(z, src),
        spectra.CMBLensing(),
    ]
    cl_th = np.asarray(spectra.angular_cls(cosmo, theory_tracers, ells, pk, pk_lin_fn=pk_lin))
    cl_lim = np.asarray(spectra.angular_cls(cosmo, theory_tracers, ells, pk))
    # Convergence instead of E-mode shear for the two source bins
    conv = np.ones((5, ells.size))
    with np.errstate(divide="ignore", invalid="ignore"):
        conv[2:4] = np.where(ells >= 2, np.sqrt(ells * (ells + 1.0) / ((ells + 2.0) * (ells - 1.0))), 0.0)
    cl_th = cl_th * conv[:, None] * conv[None]
    cl_lim = cl_lim * conv[:, None] * conv[None]
    cl_kk_full = jnp.asarray(cl_th[4, 4])

    # The spectra the mocks realise: the shell spectra projected with the mocks' own linear
    # weights (number counts and source convergence; the CMB plane carries a separate tail)
    a_src = np.asarray(lensing.born_source_weights(jnp.asarray(np.concatenate([w_lens, w_src])), z_eff, w_l, chi, h_over_h0, cosmo.omega_m))
    m_fields = np.concatenate([w_lens * bias[:, None] + (5 * mag - 2) * a_src[:2], a_src[2:]])
    cl_shell = np.einsum("as,stl,bt->abl", m_fields, np.asarray(cls_shells), m_fields)

    gls = lognormal.solve_gaussian_spectra(cls_shells, ncorr=3, ncorr_full_below_ell=50, nthreads=8)
    gls, _ = lognormal.ensure_positive_definite(gls)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    n_sh = len(shells)
    n_alm_real = 2 * sht.nalm(lmax) - lmax - 1
    measured = []
    t0 = time.perf_counter()
    for r in range(n_real):
        key = jax.random.key(1000 + r)
        k1, k2 = jax.random.split(key)
        latents = jax.random.normal(k1, (n_sh, n_alm_real))
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=3, ncorr_full_below_ell=50)
        delta = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax)
        res = lensing.born_lensing(
            delta, z_eff, w_l, chi, h_over_h0, cosmo.omega_m,
            nz_weights=jnp.asarray(np.concatenate([w_lens, w_src])), chi_cmb=chi_cmb,
            cl_cmb_full=cl_kk_full, shell_cls=cls_shells, ncorr=3, ncorr_full_below_ell=50,
            tail_key=k2, lmax=lmax, return_shells=False,
        )
        kappa = np.asarray(res.kappa_sources)
        dg = np.einsum("bs,sp->bp", w_lens * bias[:, None], np.asarray(delta)) + (5 * mag - 2) * kappa[:2]
        maps = np.concatenate([dg, kappa[2:], np.asarray(res.kappa_cmb)[None]])
        alm = jnp.stack([lensing.kappa_to_alm(jnp.asarray(m), lmax=lmax) for m in maps])
        measured.append(np.asarray(sht.alm2cl(alm[:, None], alm[None], lmax)))
        if r == 0:
            print(f"mock 0 done in {time.perf_counter() - t0:.1f} s", flush=True)
    measured = np.array(measured)
    mean = measured.mean(axis=0)
    err = measured.std(axis=0, ddof=1) / np.sqrt(n_real)

    edges = np.unique(np.round(np.geomspace(2, 0.75 * lmax, 16)).astype(int))
    out = {"n_realisations": n_real, "nside": nside, "lmax": lmax, "n_shells": n_sh, "bands": edges.tolist()}
    names = ["g1", "g2", "k1", "k2", "kcmb"]
    band = lambda c: np.array([c[lo:hi].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    pulls = {"nonlimber": {}, "limber": {}, "shells": {}}
    for i in range(5):
        for j in range(i, 5):
            m = band(mean[i, j])
            e = np.array([np.sqrt(np.sum(err[i, j, lo:hi] ** 2)) / (hi - lo) for lo, hi in zip(edges[:-1], edges[1:])])
            pair = f"{names[i]}x{names[j]}"
            pulls["nonlimber"][pair] = ((m - band(cl_th[i, j])) / e).tolist()
            pulls["limber"][pair] = ((m - band(cl_lim[i, j])) / e).tolist()
            if j < 4:
                pulls["shells"][pair] = ((m - band(cl_shell[i, j])) / e).tolist()
    for name, p in pulls.items():
        out[f"pulls_{name}"] = p
        out[f"chi2_{name}"] = float(sum(np.sum(np.square(v)) for v in p.values()))
        out[f"n_points_{name}"] = int(sum(len(v) for v in p.values()))
    # How much the 100-Mpc shells smooth the number-count auto-spectra relative to the continuous theory
    out["shell_over_continuous_gg"] = {
        f"{names[i]}x{names[i]}": (band(cl_shell[i, i]) / band(cl_th[i, i])).tolist() for i in range(2)
    }
    print(f"mocks: chi2 non-Limber {out['chi2_nonlimber']:.1f}, Limber {out['chi2_limber']:.1f} ({out['n_points_nonlimber']} band powers); "
          f"against the shells' own projection {out['chi2_shells']:.1f} ({out['n_points_shells']})", flush=True)
    store["mocks"] = out


PARTS = {"physics": part_physics, "n5k": part_n5k, "ccl": part_ccl, "camb": part_camb, "real": part_real, "grad": part_grad, "tatt": part_tatt, "mocks": part_mocks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", nargs="+", default=list(PARTS), choices=list(PARTS))
    args = parser.parse_args()
    for name in args.part:
        part = {}
        PARTS[name](part)
        store = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        store.update(part)
        RESULTS.write_text(json.dumps(store, indent=2) + "\n")


if __name__ == "__main__":
    main()
