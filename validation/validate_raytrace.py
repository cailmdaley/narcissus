"""Born and ray-traced lensing against the Takahashi et al. (2017) full-sky ray-tracing suite.

The suite publishes, for each realisation, the projected overdensity of its 42 matter
shells (150 Mpc/h thick, nside 4096) and the convergence, shear and rotation obtained by
multi-plane ray tracing through those same shells (GRayTrix) for source planes at the
shell boundaries. Feeding the published shells through narcissus isolates the lensing
calculation from the matter model:

  born     narcissus Born sums (`lensing.born_weights`) with point weights at the plane
           centres (the discrete Born limit of the ray tracing) and with 16-node quadrature
           over the shell cells (the narcissus default);
  trace    narcissus multi-plane ray tracing (`raytrace.raytrace`) through the same shells;
  compare  power spectra, difference spectra, E/B modes, rotation, one-point moments, PDF
           and peak counts of each against the published ray-traced maps, with every
           difference expressed as a fraction of a Stage-IV statistical error;
  cmb      ray tracing to the last-scattering surface (z = 1100) through all 42 shells at
           nside 2048: CMB-lensing convergence, rotation and curl against Born and against
           the published rotation map;
  pm       particle-mesh lightcone shells (`narcissus.fields.nbody.pm_shells`, true frame) on the same
           150 Mpc/h edges and cosmology, 25 shells to z = 2.05, nside 2048           [GPU];
  lognormal  lognormal shells (`narcissus.fields.lognormal`) on the same edges from CAMB halofit spectra;
  trueframe  Born against ray tracing through true-frame shells (PM or lognormal): convergence
           power, skewness, PDF and peaks at z_s = 1.03 and 2.05, and the painting-position test;
  scatter  Born against ray tracing in several realisations (power, skewness, PDF and peaks at
           z_s = 1.03 and 2.05), from the `born` and `trace` outputs of each;
  theory   the leading-order rotation spectrum (Pratten & Lewis 2016, Eq. 3.8) for the galaxy
           source planes, in the Limber approximation with CAMB's nonlinear matter power for the
           simulation cosmology;
  tracebins  narcissus ray tracing of the same tomographic samples (`raytrace(..., nz_weights=...)`);
  bins     tomographic convergence spectra of Euclid-like and UNIONS-like source samples
           built from the 30 published source planes to z = 2.94, Born against ray-traced,
           and the chi^2 shift of the full tomographic data vector under Gaussian errors.

Usage (one stage per Slurm job; see docs/validation/raytrace.md):
    python validation/validate_raytrace.py born    --realisation 0
    python validation/validate_raytrace.py trace   --realisation 0
    python validation/validate_raytrace.py compare --realisation 0
    python validation/validate_raytrace.py cmb     --realisation 0
    python validation/validate_raytrace.py pm --seed 100            (GPU)
    python validation/validate_raytrace.py lognormal --seed 100
    python validation/validate_raytrace.py trueframe --shells pm_seed100
    python validation/validate_raytrace.py scatter --realisations 0 1
    python validation/validate_raytrace.py theory
    python validation/validate_raytrace.py tracebins --realisation 0
    python validation/validate_raytrace.py bins    --realisation 0

Intermediate maps go to $RAYTRACE_WORK (default /scratch/$USER/narcissus-campaign/raytrace/work);
numbers to validation/results/raytrace_takahashi.json.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("TAKAHASHI_DATA", f"/scratch/{os.environ.get('USER')}/narcissus-campaign/raytrace/takahashi/nres12"))
WORK = Path(os.environ.get("RAYTRACE_WORK", f"/scratch/{os.environ.get('USER')}/narcissus-campaign/raytrace/work"))

NSIDE = 4096
NPIX = 12 * NSIDE**2
N_SHELLS = 42
DCHI = 150.0  # shell thickness, Mpc/h
D_H = 2997.92458  # Hubble distance, Mpc/h
OMEGA_M = 0.279
SOURCES = [4, 9, 12, 16, 21, 25]  # source-plane file numbers zs<n>, at n * 150 Mpc/h
LMAX_TRACE = 2 * NSIDE
LMAX_SPEC = 6000

# Stage-IV statistical errors: one tomographic bin of a Euclid-like survey.
FSKY = 0.36
N_EFF = 3.0  # arcmin^-2 per bin
SIGMA_E = 0.26  # per component


def shells_memmap(realisation: int) -> np.ndarray:
    """`(42, npix)` float32 memmap of the shell overdensities `Sigma / mean(Sigma) - 1`.

    Fortran sequential records: 42 records `(kplane int32, z float32)`, then for each shell a
    record `kplane` and a record of `npix` float32.
    """
    path = DATA / f"allskymap_nres12r{realisation:03d}.delta_shell.dat"
    offset = N_SHELLS * 16 + 16
    return np.lib.stride_tricks.as_strided(
        np.memmap(path, dtype=np.float32, mode="r", offset=offset),
        shape=(N_SHELLS, NPIX),
        strides=((NPIX * 4 + 20), 4),
    )


def shell_redshifts(realisation: int) -> np.ndarray:
    path = DATA / f"allskymap_nres12r{realisation:03d}.delta_shell.dat"
    raw = np.fromfile(path, dtype=np.uint8, count=N_SHELLS * 16)
    rec = raw.reshape(N_SHELLS, 16)
    return np.frombuffer(rec[:, 8:12].tobytes(), dtype=np.float32).astype(np.float64)


def read_raytraced(realisation: int, zs: int) -> dict[str, np.ndarray]:
    """Published `kappa, gamma1, gamma2, omega` maps of source plane `zs` (float32, RING)."""
    path = DATA / f"allskymap_nres12r{realisation:03d}.zs{zs}.mag.dat"
    with open(path, "rb") as f:
        f.read(4)
        nside = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        npix = int(np.fromfile(f, dtype=np.int64, count=1)[0])
        f.read(4)
        assert nside == NSIDE and npix == NPIX
        out = {}
        for name in ("kappa", "gamma1", "gamma2", "omega"):
            f.read(4)
            out[name] = np.fromfile(f, dtype=np.float32, count=npix)
            f.read(4)
    return out


def geometry(z_shells: np.ndarray):
    """Plane distances, redshifts, Hubble rates and lensing widths in narcissus units (c / H0)."""
    chi = (np.arange(N_SHELLS) + 0.5) * DCHI / D_H
    zz = np.linspace(0.0, 12.0, 200001)
    e = np.sqrt(OMEGA_M * (1.0 + zz) ** 3 + 1.0 - OMEGA_M)
    chi_z = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / e[1:] + 1.0 / e[:-1]) * np.diff(zz))])
    z_eff = np.interp(chi, chi_z, zz)
    h_over_h0 = np.sqrt(OMEGA_M * (1.0 + z_eff) ** 3 + 1.0 - OMEGA_M)
    w_lens = (DCHI / D_H) * h_over_h0
    edges = np.arange(N_SHELLS + 1) * DCHI / D_H
    return chi, z_eff, h_over_h0, w_lens, edges, np.interp(np.asarray(SOURCES) * DCHI / D_H, chi_z, zz)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def stage_born(realisation: int) -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing

    shells = shells_memmap(realisation)
    chi, z_eff, h_over_h0, w_lens, edges, _ = geometry(shell_redshifts(realisation))
    chi_src = np.asarray(SOURCES) * DCHI / D_H
    weights = {
        "point": np.asarray(lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=False)),
        "quad": np.asarray(lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, OMEGA_M, chi_edges=edges)),
    }
    out = WORK / f"r{realisation:03d}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    acc = {k: np.zeros((len(SOURCES), NPIX), dtype=np.float64) for k in weights}
    for j in range(N_SHELLS):
        d = np.asarray(shells[j], dtype=np.float64)
        for k, w in weights.items():
            for i in range(len(SOURCES)):
                if w[i, j] != 0.0:
                    acc[k][i] += w[i, j] * d
    for k in weights:
        for i, zs in enumerate(SOURCES):
            np.save(out / f"born_{k}_zs{zs}.npy", acc[k][i].astype(np.float32))
    print(f"born sums: {time.perf_counter() - t0:.1f} s, peak RSS {_rss_gb():.1f} GB", flush=True)
    np.save(out / "born_weights.npy", np.stack([weights["point"], weights["quad"]]))


def stage_trace(realisation: int, nthreads: int, deflect_rays: bool) -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import raytrace

    shells = shells_memmap(realisation)
    chi, z_eff, h_over_h0, w_lens, _, _ = geometry(shell_redshifts(realisation))
    chi_src = np.asarray(SOURCES) * DCHI / D_H
    n_used = int(np.searchsorted(chi, chi_src.max()))
    t0 = time.perf_counter()
    res = raytrace.raytrace(
        shells[:n_used], z_eff[:n_used], w_lens[:n_used], chi[:n_used], h_over_h0[:n_used], OMEGA_M, chi_src,
        lmax=LMAX_TRACE, epsilon=1e-6, nthreads=nthreads, deflect_rays=deflect_rays,
    )
    jax.block_until_ready(res)
    wall = time.perf_counter() - t0
    out = WORK / f"r{realisation:03d}"
    tag = "trace" if deflect_rays else "lenslens"
    fields = ("kappa", "gamma1", "gamma2", "omega") + (("ra", "dec") if deflect_rays else ())
    for i, zs in enumerate(SOURCES):
        np.savez(out / f"{tag}_zs{zs}.npz", **{k: np.asarray(getattr(res, k)[i]) for k in fields})
    info = {"deflect_rays": deflect_rays, "wall_s": wall, "peak_rss_gb": _rss_gb(), "planes": n_used, "nside": NSIDE, "lmax": LMAX_TRACE,
            "nthreads": nthreads, "sources": SOURCES}
    (out / f"{tag}_info.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _alm(m, lmax=LMAX_SPEC):
    import healpy as hp

    return hp.map2alm(np.asarray(m, dtype=np.float64), lmax=lmax, use_pixel_weights=True,
                      datapath=os.environ.get("HEALPY_DATAPATH"))


def _alm_spin2(g1, g2, lmax=LMAX_SPEC):
    import healpy as hp

    return hp.map2alm_spin([np.asarray(g1, np.float64), np.asarray(g2, np.float64)], 2, lmax=lmax)


def _cl(a, b=None):
    import healpy as hp

    return hp.alm2cl(a, a if b is None else b)


def _noise_cl() -> float:
    return SIGMA_E**2 / (N_EFF * (180.0 * 60.0 / np.pi) ** 2)


def _band_dchi2(cl_a, cl_b, cl_ref, ell_edges, ell, lmax_cut) -> float:
    """Shift of a Stage-IV single-bin chi^2 when band powers move from `cl_b` to `cl_a` (Gaussian errors)."""
    chi2 = 0.0
    for lo, hi in zip(ell_edges[:-1], ell_edges[1:]):
        sel = (ell >= lo) & (ell < min(hi, lmax_cut + 1))
        if not sel.any():
            continue
        n_modes = np.sum((2 * ell[sel] + 1) * FSKY)
        sigma = np.sqrt(2.0 / n_modes) * (np.mean(cl_ref[sel]) + _noise_cl())
        chi2 += float((np.mean(cl_a[sel] - cl_b[sel]) / sigma) ** 2)
    return chi2


def _stat_chi2(delta: np.ndarray, patches: np.ndarray) -> float:
    """Delta^T C^-1 Delta with the Stage-IV covariance from sky patches (Hartlap-corrected), non-empty bins."""
    keep = np.std(patches, axis=0) > 0
    n_p, n_d = patches.shape[0], int(keep.sum())
    cov = np.cov(patches[:, keep].T) / (FSKY * n_p)
    return float(delta[keep] @ np.linalg.solve(cov, delta[keep]) * (n_p - n_d - 2) / (n_p - 1))


def _bands(ell_edges, ell, values):
    return [float(np.mean(values[(ell >= lo) & (ell < hi)])) for lo, hi in zip(ell_edges[:-1], ell_edges[1:])]


def _one_point(kappa_maps: dict[str, np.ndarray], smoothing_arcmin: float, noise: bool, rng_seed: int):
    """Moments, PDF and peak counts of Gaussian-smoothed maps, with Stage-IV errors from sky patches."""
    import healpy as hp

    nside_out = 2048
    npix = 12 * nside_out**2
    sigma = np.deg2rad(smoothing_arcmin / 60.0)
    rng = np.random.default_rng(rng_seed)
    noise_alm = None
    if noise:
        pix_area = 4 * np.pi / npix * (180 * 60 / np.pi) ** 2
        noise_map = rng.normal(size=npix) * SIGMA_E / np.sqrt(N_EFF * pix_area)
        noise_alm = hp.map2alm(noise_map, lmax=3 * nside_out - 1, iter=0)
    beam = hp.gauss_beam(sigma * np.sqrt(8 * np.log(2)), lmax=3 * nside_out - 1)
    smoothed = {}
    for name, m in kappa_maps.items():
        alm = hp.map2alm(hp.ud_grade(np.asarray(m, np.float64), nside_out), lmax=3 * nside_out - 1, iter=1)
        if noise_alm is not None:
            alm = alm + noise_alm
        smoothed[name] = hp.alm2map(hp.almxfl(alm, beam), nside_out, lmax=3 * nside_out - 1)
    ref = next(iter(smoothed))
    std = float(np.std(smoothed[ref]))
    nu_edges = np.linspace(-4.0, 6.0, 21)
    neighbours = hp.get_all_neighbours(nside_out, np.arange(npix))
    patch = hp.ang2pix(4, *hp.pix2ang(nside_out, np.arange(npix)))
    n_patch = 12 * 16
    n_bins = nu_edges.size - 1
    counts = np.bincount(patch, minlength=n_patch).astype(float)
    out = {}
    for name, m in smoothed.items():
        is_peak = np.ones(npix, dtype=bool)
        for row in neighbours:
            is_peak &= (m > m[row]) | (row < 0)
        nu_bin = np.digitize(m / std, nu_edges) - 1
        inside = (nu_bin >= 0) & (nu_bin < n_bins)
        mean = np.bincount(patch, m, n_patch) / counts
        dev = m - mean[patch]
        var = np.bincount(patch, dev**2, n_patch) / counts
        m3 = np.bincount(patch, dev**3, n_patch) / counts
        m4 = np.bincount(patch, dev**4, n_patch) / counts
        pdf = np.bincount(patch[inside] * n_bins + nu_bin[inside], minlength=n_patch * n_bins).reshape(n_patch, n_bins)
        sel = inside & is_peak
        peaks = np.bincount(patch[sel] * n_bins + nu_bin[sel], minlength=n_patch * n_bins).reshape(n_patch, n_bins)
        per_patch = np.concatenate([
            np.stack([var, m3, m3 / var**1.5, m4 / var**2 - 3.0], -1), pdf / counts[:, None], peaks.astype(float)
        ], axis=1)
        out[name] = {"full": per_patch.mean(axis=0), "patches": per_patch}
    return out, nu_edges, std


def _position_choice(kappa_born_alm, tr, ell_edges, ell, cl_tak, e_b_tak) -> dict:
    """Born fields placed at observed positions: evaluated there, or carried from the unlensed positions.

    A galaxy seen at `theta` has its source at `beta(theta)` (from the ray tracing). Painting the
    Born field at `theta` gives the field `kappa(theta)`; drawing the galaxy at `beta`, painting
    `kappa(beta)` and then moving it to `theta` gives `kappa(beta(theta))`, a remapped field.
    Spectra of both against the ray-traced truth.
    """
    import ducc0
    import healpy as hp

    lmax = LMAX_SPEC
    nthreads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    loc = np.stack([np.deg2rad(90.0 - tr["dec"].astype(np.float64)), np.deg2rad(tr["ra"].astype(np.float64)) % (2 * np.pi)], -1)
    fl = -np.sqrt(np.maximum((ell + 2.0) * (ell - 1.0), 0) / np.maximum(ell * (ell + 1.0), 1))
    e_alm = hp.almxfl(kappa_born_alm, fl)
    k_remap = ducc0.sht.synthesis_general(alm=kappa_born_alm[None].astype(np.complex128), spin=0, lmax=lmax, loc=loc,
                                          epsilon=1e-7, nthreads=nthreads)[0]
    g_remap = ducc0.sht.synthesis_general(alm=np.stack([e_alm, 0 * e_alm]).astype(np.complex128), spin=2, lmax=lmax,
                                          loc=loc, epsilon=1e-7, nthreads=nthreads)
    del loc
    a_k = _alm(k_remap)
    a_g = _alm_spin2(g_remap[0], g_remap[1])
    cl_born = _cl(kappa_born_alm)
    return {
        "kappa_remapped_over_born": _bands(ell_edges, ell, _cl(a_k) / cl_born),
        "kappa_born_over_raytraced": _bands(ell_edges, ell, cl_born / cl_tak),
        "kappa_remapped_over_raytraced": _bands(ell_edges, ell, _cl(a_k) / cl_tak),
        "shearE_remapped_over_raytraced": _bands(ell_edges, ell, _cl(a_g[0]) / _cl(e_b_tak[0])),
        "shearE_born_over_raytraced": _bands(ell_edges, ell, _cl(e_alm) / _cl(e_b_tak[0])),
        "shearB_remapped": _bands(ell_edges, ell, _cl(a_g[1])),
        "remapped_cross_born_coeff": _bands(ell_edges, ell, _cl(a_k, kappa_born_alm) / np.sqrt(_cl(a_k) * cl_born)),
    }


def stage_compare(realisation: int) -> None:
    import healpy as hp

    rdir = WORK / f"r{realisation:03d}"
    chi, z_eff, *_ , z_src = geometry(shell_redshifts(realisation))
    ell = np.arange(LMAX_SPEC + 1)
    ell_edges = np.unique(np.round(np.geomspace(20, LMAX_SPEC, 25)).astype(int))
    report = {"realisation": realisation, "nside": NSIDE, "lmax": LMAX_SPEC, "fsky": FSKY, "n_eff": N_EFF,
              "sigma_e": SIGMA_E, "ell_edges": ell_edges.tolist(), "sources": []}
    have_trace = (rdir / f"trace_zs{SOURCES[0]}.npz").exists()
    for zs, z in zip(SOURCES, z_src):
        t0 = time.perf_counter()
        tak = read_raytraced(realisation, zs)
        maps = {
            "takahashi": tak["kappa"],
            "born_point": np.load(rdir / f"born_point_zs{zs}.npy"),
            "born_quad": np.load(rdir / f"born_quad_zs{zs}.npy"),
        }
        tr = np.load(rdir / f"trace_zs{zs}.npz") if have_trace else None
        if tr is not None:
            maps["narcissus_rt"] = tr["kappa"]
        ll = np.load(rdir / f"lenslens_zs{zs}.npz") if (rdir / f"lenslens_zs{zs}.npz").exists() else None
        if ll is not None:
            maps["narcissus_lenslens"] = ll["kappa"]
        alms = {k: _alm(v) for k, v in maps.items()}
        cls = {k: _cl(a) for k, a in alms.items()}
        entry = {"zs_file": zs, "z_source": float(z), "cl": {}, "diff_cl": {},
                 "cross_coeff": {}, "dchi2_stage4": {}, "band_ratio": {}}
        for k in maps:
            entry["cl"][k] = _bands(ell_edges, ell, cls[k])
            if k == "takahashi":
                continue
            entry["band_ratio"][k] = [
                b / t for b, t in zip(_bands(ell_edges, ell, cls[k]), _bands(ell_edges, ell, cls["takahashi"]))
            ]
            entry["diff_cl"][k] = _bands(ell_edges, ell, _cl(alms[k] - alms["takahashi"]))
            entry["cross_coeff"][k] = _bands(
                ell_edges, ell, _cl(alms[k], alms["takahashi"]) / np.sqrt(cls[k] * cls["takahashi"] + 1e-300)
            )
            for ref_name in ("takahashi", "narcissus_rt"):
                if ref_name == k or ref_name not in cls:
                    continue
                for lmax_cut in (3000, 5000):
                    entry["dchi2_stage4"][f"{k}_vs_{ref_name}_lmax{lmax_cut}"] = _band_dchi2(
                        cls[k], cls[ref_name], cls["takahashi"], np.asarray(ell_edges), ell, lmax_cut)
        # Shear E/B and rotation from the published and narcissus ray tracing.
        # The published shear has the opposite sign to `lensing.kappa_to_shear` (physical Hessian in
        # the (e_theta, e_phi) basis); flip it into the narcissus convention.
        e_b = _alm_spin2(-tak["gamma1"], -tak["gamma2"])
        entry["takahashi_shear_E_over_kappa"] = _bands(ell_edges, ell, _cl(e_b[0]) / cls["takahashi"])
        entry["takahashi_shear_B"] = _bands(ell_edges, ell, _cl(e_b[1]))
        entry["takahashi_omega"] = _bands(ell_edges, ell, _cl(_alm(tak["omega"])))
        ks = hp.almxfl(alms["takahashi"], -np.sqrt(np.maximum((ell + 2.0) * (ell - 1.0), 0) / np.maximum(ell * (ell + 1.0), 1)))
        entry["takahashi_shear_E_cross_ks"] = _bands(ell_edges, ell, _cl(e_b[0], ks) / np.sqrt(_cl(e_b[0]) * _cl(ks) + 1e-300))
        if tr is not None:
            e_b_rt = _alm_spin2(tr["gamma1"], tr["gamma2"])
            om_rt = _alm(tr["omega"])
            om_tak = _alm(tak["omega"])
            entry["narcissus_rt_shear_B"] = _bands(ell_edges, ell, _cl(e_b_rt[1]))
            entry["narcissus_rt_omega"] = _bands(ell_edges, ell, _cl(om_rt))
            if ll is not None:
                om_ll = _alm(ll["omega"])
                entry["narcissus_lenslens_omega"] = _bands(ell_edges, ell, _cl(om_ll))
                entry["omega_cross_coeff_lenslens"] = _bands(ell_edges, ell, _cl(om_ll, om_tak) / np.sqrt(_cl(om_ll) * _cl(om_tak) + 1e-300))
                entry["omega_residual_lenslens"] = _bands(ell_edges, ell, _cl(om_ll - om_tak) / _cl(om_tak))
            entry["omega_cross_coeff"] = _bands(ell_edges, ell, _cl(om_rt, om_tak) / np.sqrt(_cl(om_rt) * _cl(om_tak) + 1e-300))
            entry["shear_E_cross_coeff_rt"] = _bands(ell_edges, ell, _cl(e_b_rt[0], e_b[0]) / np.sqrt(_cl(e_b_rt[0]) * _cl(e_b[0]) + 1e-300))
            theta, phi = hp.pix2ang(NSIDE, np.arange(NPIX))
            dra = np.deg2rad(tr["ra"].astype(np.float64)) - phi
            ddec = np.deg2rad(tr["dec"].astype(np.float64)) - (np.pi / 2 - theta)
            entry["deflection_rms_arcmin"] = float(np.rad2deg(np.sqrt(np.mean(
                (np.angle(np.exp(1j * dra)) * np.sin(theta)) ** 2 + ddec**2))) * 60.0)
            del theta, phi, dra, ddec
            entry["position_choice"] = _position_choice(alms["born_point"], tr, ell_edges, ell, cls["takahashi"], e_b)
        # One-point statistics, noiseless and with Stage-IV shape noise.
        one = {}
        for noise in (False, True):
            for smooth in (2.0, 5.0):
                stats, nu_edges, std = _one_point(maps, smooth, noise, rng_seed=realisation)
                key = f"{'noisy' if noise else 'noiseless'}_{smooth:g}arcmin"
                ref = stats["takahashi"]
                cov = np.cov(ref["patches"].T) / (FSKY * 192)
                err = np.sqrt(np.diag(cov))
                one[key] = {"sigma_ref": std, "nu_edges": nu_edges.tolist(), "stats": {}}
                for name, st in stats.items():
                    d = st["full"] - ref["full"]
                    one[key]["stats"][name] = {
                        "variance": float(st["full"][0]), "third_moment": float(st["full"][1]),
                        "skewness": float(st["full"][2]), "kurtosis": float(st["full"][3]),
                        "pdf": st["full"][4:24].tolist(), "peaks_per_patch": st["full"][24:44].tolist(),
                        "delta_over_sigma_stage4": (d / np.where(err > 0, err, np.inf)).tolist(),
                    }
                    for ref_name in ("takahashi", "narcissus_rt"):
                        if ref_name == name or ref_name not in stats:
                            continue
                        dd = st["full"] - stats[ref_name]["full"]
                        one[key]["stats"][name][f"chi2_vs_{ref_name}"] = {
                            "moments": _stat_chi2(dd[1:3], ref["patches"][:, 1:3]),
                            "pdf": _stat_chi2(dd[4:24], ref["patches"][:, 4:24]),
                            "peaks": _stat_chi2(dd[24:44], ref["patches"][:, 24:44]),
                        }
                        one[key]["stats"][name][f"delta_over_sigma_vs_{ref_name}"] = (dd / np.where(err > 0, err, np.inf)).tolist()
                one[key]["err_stage4"] = err.tolist()
        entry["one_point"] = one
        report["sources"].append(entry)
        print(f"zs{zs} (z = {z:.3f}) done in {time.perf_counter() - t0:.0f} s", flush=True)
        (ROOT / "validation" / "results").mkdir(exist_ok=True)
        (ROOT / "validation" / "results" / "raytrace_takahashi.json").write_text(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------
# True-frame shells
# ---------------------------------------------------------------------------

TF_SHELLS = 25
TF_NSIDE = 2048
TF_SOURCES = (16, 25)
TF_LMAX = 2 * TF_NSIDE


def _tf_cosmology():
    from narcissus.cosmology import theory

    return theory.Cosmology(omega_m=OMEGA_M, omega_b=0.046, h=0.7, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0, w0=-1.0)


def stage_pm(seed: int) -> None:
    """Particle-mesh shells, 512^3 particles in a 1000 Mpc/h box, on the Takahashi shell edges."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import nbody

    h = 0.7
    k, pk = np.loadtxt(DATA.parent / "linear_matter_pk.txt", unpack=True)
    box = 1000.0 / h
    edges = np.arange(TF_SHELLS + 1) * DCHI / h

    @jax.jit
    def run(latents):
        delta = nbody.linear_field(latents, box, jnp.asarray(k * h), jnp.asarray(pk / h**3))
        return nbody.pm_shells(_tf_cosmology(), delta, box_size=box, chi_edges=edges, nside=TF_NSIDE)

    latents = jax.random.normal(jax.random.key(seed), (512,) * 3, dtype=jnp.float32)
    t0 = time.perf_counter()
    shells = np.asarray(jax.block_until_ready(run(latents)), dtype=np.float32)
    out = WORK / "trueframe"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"pm_seed{seed}.npy", shells)
    print(f"pm seed {seed}: {time.perf_counter() - t0:.0f} s, shell means {shells.mean(axis=1).round(4).tolist()}", flush=True)


def stage_lognormal(seed: int, nthreads: int) -> None:
    """Lognormal shells on the same edges, from CAMB halofit (Takahashi 2012) total-matter spectra."""
    import camb
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing, lognormal, nbody, sht

    h = 0.7
    pars = camb.set_params(H0=100 * h, ombh2=0.046 * h**2, omch2=(OMEGA_M - 0.046) * h**2, mnu=0.0,
                           num_massive_neutrinos=0, ns=0.97, As=2.2e-9, halofit_version="takahashi")
    pars.set_matter_power(redshifts=[0.0], kmax=10.0)
    pars.InitPower.set_params(As=2.2e-9 * (0.82 / camb.get_results(pars).get_sigma8_0()) ** 2, ns=0.97)
    pars.NonLinear = camb.model.NonLinear_both
    windows = nbody.shell_windows(_tf_cosmology(), np.arange(TF_SHELLS + 1) * DCHI / h)
    cls = lensing.camb_matter_shell_cls(pars, TF_LMAX, windows)
    kw = dict(ncorr=3, ncorr_full_below_ell=50)
    gls = lognormal.solve_gaussian_spectra(cls, nthreads=nthreads, **kw)
    gls, _ = lognormal.ensure_positive_definite(gls)
    variances = lognormal.cl2var(jax.numpy.diagonal(gls, axis1=0, axis2=1).T)
    latents = jax.random.normal(jax.random.key(seed), (TF_SHELLS, 2 * sht.nalm(TF_LMAX) - TF_LMAX - 1))
    alms = lognormal.correlate_latents(gls, latents, lmax=TF_LMAX, **kw)
    shells = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, TF_NSIDE, lmax=TF_LMAX, nthreads=nthreads)
    out = WORK / "trueframe"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"lognormal_seed{seed}.npy", np.asarray(shells, dtype=np.float32))
    print(f"lognormal seed {seed} written", flush=True)


def stage_trueframe(name: str, nthreads: int) -> None:
    """Born (plane centres) against full ray tracing through true-frame shells."""
    import ducc0
    import healpy as hp
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing, raytrace

    shells = np.load(WORK / "trueframe" / f"{name}.npy")
    shells -= shells.mean(axis=1, keepdims=True)  # sample-variance monopoles of the nearest shells
    chi, z_eff, h_over_h0, w_lens, _, _ = geometry(shell_redshifts(0))
    chi, z_eff, h_over_h0, w_lens = chi[:TF_SHELLS], z_eff[:TF_SHELLS], h_over_h0[:TF_SHELLS], w_lens[:TF_SHELLS]
    chi_src = np.asarray(TF_SOURCES) * DCHI / D_H
    t0 = time.perf_counter()
    res = raytrace.raytrace(shells, z_eff, w_lens, chi, h_over_h0, OMEGA_M, chi_src, lmax=TF_LMAX, epsilon=1e-6,
                            nthreads=nthreads)
    print(f"{name}: traced in {time.perf_counter() - t0:.0f} s", flush=True)
    w = np.asarray(lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=False))
    ell = np.arange(TF_LMAX + 1)
    ell_edges = np.unique(np.round(np.geomspace(20, TF_LMAX, 22)).astype(int))
    alm = lambda m: hp.map2alm(np.asarray(m, np.float64), lmax=TF_LMAX, iter=3)
    report = {"shells": name, "nside": TF_NSIDE, "lmax": TF_LMAX, "ell_edges": ell_edges.tolist(), "sources": {}}
    for i, zs in enumerate(TF_SOURCES):
        born = np.zeros(shells.shape[1])
        for j in range(TF_SHELLS):
            if w[i, j] != 0.0:
                born += w[i, j] * np.asarray(shells[j], dtype=np.float64)
        rt_k = np.asarray(res.kappa[i], dtype=np.float64)
        a_b, a_r = alm(born), alm(rt_k)
        cl_b, cl_r = hp.alm2cl(a_b), hp.alm2cl(a_r)
        e_rt = hp.map2alm_spin([np.asarray(res.gamma1[i], np.float64), np.asarray(res.gamma2[i], np.float64)], 2, lmax=TF_LMAX)
        theta, phi = hp.pix2ang(TF_NSIDE, np.arange(shells.shape[1]))
        d = np.arccos(np.clip(np.sin(theta) * np.sin(np.deg2rad(90 - np.asarray(res.dec[i], np.float64)))
                              * np.cos(phi - np.deg2rad(np.asarray(res.ra[i], np.float64)))
                              + np.cos(theta) * np.cos(np.deg2rad(90 - np.asarray(res.dec[i], np.float64))), -1, 1))
        entry = {
            "z_source": {16: 1.0334, 25: 2.0548}[zs],
            "deflection_rms_arcmin": float(np.rad2deg(np.sqrt(np.mean(d**2))) * 60.0),
            "born_over_raytraced": _bands(ell_edges, ell, cl_b / cl_r),
            "residual_power": _bands(ell_edges, ell, hp.alm2cl(a_b - a_r) / cl_r),
            "dchi2_born_lmax3000": _band_dchi2(cl_b, cl_r, cl_r, ell_edges, ell, 3000),
            "rotation_cl": _bands(ell_edges, ell, hp.alm2cl(alm(res.omega[i]))),
            "shear_B_cl": _bands(ell_edges, ell, hp.alm2cl(e_rt[1])),
        }
        del theta, phi, d
        tr = {"ra": np.asarray(res.ra[i]), "dec": np.asarray(res.dec[i])}
        fl = -np.sqrt(np.maximum((ell + 2.0) * (ell - 1.0), 0) / np.maximum(ell * (ell + 1.0), 1))
        e_born = hp.almxfl(a_b, fl)
        loc = np.stack([np.deg2rad(90.0 - tr["dec"].astype(np.float64)), np.deg2rad(tr["ra"].astype(np.float64)) % (2 * np.pi)], -1)
        g_remap = ducc0.sht.synthesis_general(alm=np.stack([e_born, 0 * e_born]).astype(np.complex128), spin=2, lmax=TF_LMAX,
                                              loc=loc, epsilon=1e-7, nthreads=nthreads)
        del loc
        a_remap = hp.map2alm_spin([g_remap[0], g_remap[1]], 2, lmax=TF_LMAX)
        cl_e = hp.alm2cl(e_rt[0])
        entry["shearE_remapped_over_raytraced"] = _bands(ell_edges, ell, hp.alm2cl(a_remap[0]) / cl_e)
        entry["shearE_born_over_raytraced"] = _bands(ell_edges, ell, hp.alm2cl(e_born) / cl_e)
        entry["dchi2_remapped_lmax3000"] = _band_dchi2(hp.alm2cl(a_remap[0]), cl_e, cl_e, ell_edges, ell, 3000)
        entry["dchi2_born_shear_lmax3000"] = _band_dchi2(hp.alm2cl(e_born), cl_e, cl_e, ell_edges, ell, 3000)
        maps = {"narcissus_rt": rt_k, "born_point": born}
        for noise in (False, True):
            for smooth in (2.0, 5.0):
                stats, _, _ = _one_point(maps, smooth, noise, rng_seed=0)
                ref = stats["narcissus_rt"]
                err = np.sqrt(np.diag(np.cov(ref["patches"].T) / (FSKY * 192)))
                dd = stats["born_point"]["full"] - ref["full"]
                entry[f"{'noisy' if noise else 'noiseless'}_{smooth:g}arcmin"] = {
                    "skewness_rt": float(ref["full"][2]), "skewness_born": float(stats["born_point"]["full"][2]),
                    "skewness_shift_sigma": float(dd[2] / err[2]),
                    "pdf_dchi2": _stat_chi2(dd[4:24], ref["patches"][:, 4:24]),
                    "peaks_dchi2": _stat_chi2(dd[24:44], ref["patches"][:, 24:44]),
                    "pdf_delta_over_sigma": (dd[4:24] / np.where(err[4:24] > 0, err[4:24], np.inf)).tolist(),
                    "peaks_delta_over_sigma": (dd[24:44] / np.where(err[24:44] > 0, err[24:44], np.inf)).tolist(),
                }
        report["sources"][f"zs{zs}"] = entry
        print(f"{name} zs{zs}: {json.dumps({k: v for k, v in entry.items() if not isinstance(v, list)})}", flush=True)
    path = ROOT / "validation" / "results" / "raytrace_trueframe.json"
    allrep = json.loads(path.read_text()) if path.exists() else {}
    allrep[name] = report
    path.write_text(json.dumps(allrep, indent=1))


# ---------------------------------------------------------------------------
# Realisation scatter
# ---------------------------------------------------------------------------


def stage_scatter(realisations: list[int]) -> None:
    """Born (plane centres) against narcissus ray tracing, per realisation, for z_s = 1.03 and 2.05."""
    ell = np.arange(LMAX_SPEC + 1)
    ell_edges = np.unique(np.round(np.geomspace(20, LMAX_SPEC, 25)).astype(int))
    out = {"sources": [16, 25], "realisations": {}}
    for r in realisations:
        rdir = WORK / f"r{r:03d}"
        entry = {}
        for zs in (16, 25):
            maps = {"narcissus_rt": np.load(rdir / f"trace_zs{zs}.npz")["kappa"],
                    "born_point": np.load(rdir / f"born_point_zs{zs}.npy")}
            cls = {k: _cl(_alm(v)) for k, v in maps.items()}
            res = {"dchi2_cl_lmax3000": _band_dchi2(cls["born_point"], cls["narcissus_rt"], cls["narcissus_rt"],
                                                    ell_edges, ell, 3000)}
            for noise in (False, True):
                for smooth in (2.0, 5.0):
                    stats, _, _ = _one_point(maps, smooth, noise, rng_seed=r)
                    ref = stats["narcissus_rt"]
                    err = np.sqrt(np.diag(np.cov(ref["patches"].T) / (FSKY * 192)))
                    d = stats["born_point"]["full"] - ref["full"]
                    res[f"{'noisy' if noise else 'noiseless'}_{smooth:g}arcmin"] = {
                        "skewness_rt": float(ref["full"][2]), "skewness_born": float(stats["born_point"]["full"][2]),
                        "skewness_shift_sigma": float(d[2] / err[2]),
                        "pdf_dchi2": _stat_chi2(d[4:24], ref["patches"][:, 4:24]),
                        "peaks_dchi2": _stat_chi2(d[24:44], ref["patches"][:, 24:44]),
                    }
            entry[f"zs{zs}"] = res
            print(f"r{r:03d} zs{zs}: {json.dumps(res)}", flush=True)
        out["realisations"][str(r)] = entry
        (ROOT / "validation" / "results" / "raytrace_scatter.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# Leading-order post-Born theory
# ---------------------------------------------------------------------------


def stage_theory() -> None:
    """Pratten & Lewis (2016) leading-order rotation spectrum, Limber.

    With `c_L(chi; chi_s)` the Limber integrand of the convergence spectrum of a source at
    `chi_s` (so `C_L(chi_s) = int dchi c_L`), the coupling is
    `Mc(L, L') = int dchi c_L(chi; chi_s) C_L'(chi)` and
        C^omega_L = 4 int d^2L'/(2 pi)^2 (L x L')^2 (L'.L'')^2 / (L'^4 L''^4) Mc(L', L''),   L'' = L - L'.
    """
    import camb
    from scipy.interpolate import RectBivariateSpline

    h = 0.7
    pars = camb.set_params(H0=100 * h, ombh2=0.046 * h**2, omch2=(OMEGA_M - 0.046) * h**2, mnu=0.0,
                           num_massive_neutrinos=0, ns=0.97, As=2.2e-9, halofit_version="takahashi")
    pars.set_matter_power(redshifts=[0.0], kmax=10.0)
    sigma8 = camb.get_results(pars).get_sigma8_0()
    pars.InitPower.set_params(As=2.2e-9 * (0.82 / sigma8) ** 2, ns=0.97)
    results = camb.get_background(pars)
    k_max = 200.0  # h/Mpc; power beyond it is set to zero rather than extrapolated
    pk = camb.get_matter_power_interpolator(pars, nonlinear=True, hubble_units=True, k_hunit=True, kmax=k_max,
                                            zmax=4.0, var1="delta_tot", var2="delta_tot")
    amp = (1.5 * OMEGA_M / D_H**2) ** 2
    sources = {f"zs{n}": n * DCHI for n in SOURCES}
    ell_out = np.unique(np.round(np.geomspace(10, 6000, 40)).astype(int)).astype(float)
    ells = np.geomspace(1.0, 3e4, 160)
    out = {"ell": ell_out.tolist(), "sources": {}}
    for name, chi_s in sources.items():
        chi = np.linspace(1.0, chi_s, 800)
        z = results.redshift_at_comoving_radial_distance(chi / h)
        pkl = np.array([np.where(l / chi < k_max, pk.P(z, np.clip(l / chi, pk.kmin, k_max), grid=False), 0.0)
                        for l in ells])
        dchi = chi[1] - chi[0]
        # C_L(chi') for sources at every chi' on the grid: Limber with kernel (chi' - chi)^2 / chi'^2
        c_lens = np.zeros((ells.size, chi.size))
        for j in range(1, chi.size):
            g = ((chi[j] - chi[:j]) / chi[j]) ** 2 * (1 + z[:j]) ** 2
            c_lens[:, j] = amp * np.sum(g * pkl[:, :j], axis=1) * dchi
        c_int = amp * ((chi_s - chi) / chi_s) ** 2 * (1 + z) ** 2 * pkl  # integrand to chi_s
        coupling = (c_int * dchi) @ c_lens.T  # Mc(L, L')
        spline = RectBivariateSpline(np.log(ells), np.log(ells), np.log(np.maximum(coupling, 1e-300)), kx=1, ky=1)
        mc = lambda a, b: np.exp(spline.ev(np.log(np.clip(a, ells[0], ells[-1])), np.log(np.clip(b, ells[0], ells[-1]))))
        lp = np.geomspace(1.0, 2e4, 600)
        phi = np.linspace(0.0, 2 * np.pi, 721)[:-1]
        LP, PH = np.meshgrid(lp, phi, indexing="ij")
        jac = LP * np.gradient(lp)[:, None] * (phi[1] - phi[0]) / (2 * np.pi) ** 2
        c_omega = []
        for L in ell_out:
            l1x, l1y = LP * np.cos(PH), LP * np.sin(PH)
            l2x, l2y = L - l1x, -l1y
            l2 = np.hypot(l2x, l2y)
            cross2 = (L * l1y) ** 2
            dot12 = l1x * l2x + l1y * l2y
            c_omega.append(4.0 * np.sum(jac * cross2 * dot12**2 / (LP**4 * l2**4) * mc(LP, l2)))
        cl_kappa = np.interp(ell_out, ells, np.sum(c_int, axis=1) * dchi)
        out["sources"][name] = {"chi_s_mpc_h": chi_s, "cl_kappa": cl_kappa.tolist(), "cl_omega": c_omega}
        print(f"{name}: C_omega(100) = {np.interp(100, ell_out, c_omega):.3e}", flush=True)
    (ROOT / "validation" / "results" / "raytrace_theory.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# CMB lensing
# ---------------------------------------------------------------------------

CHI_CMB = 9900.0  # Mpc/h, the published last-scattering source plane (zs66)
NSIDE_CMB = 2048


def stage_cmb(realisation: int, nthreads: int) -> None:
    import healpy as hp
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing, raytrace

    shells = shells_memmap(realisation)
    chi, z_eff, h_over_h0, w_lens, edges, _ = geometry(shell_redshifts(realisation))
    deltas = np.stack([hp.ud_grade(np.asarray(shells[j]), NSIDE_CMB) for j in range(N_SHELLS)]).astype(np.float32)
    chi_src = np.array([CHI_CMB / D_H])
    lmax = 2 * NSIDE_CMB
    runs = {}
    for name, deflect in (("full", True), ("lenslens", False)):
        t0 = time.perf_counter()
        res = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, OMEGA_M, chi_src, lmax=lmax,
                                epsilon=1e-6, nthreads=nthreads, deflect_rays=deflect)
        runs[name] = {k: np.asarray(getattr(res, k)[0], dtype=np.float64) for k in ("kappa", "gamma1", "gamma2", "omega")}
        print(f"cmb {name}: {time.perf_counter() - t0:.0f} s, peak RSS {_rss_gb():.0f} GB", flush=True)
    w = np.asarray(lensing.born_weights(chi_src[0], z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=False))
    born = np.tensordot(w, deltas.astype(np.float64), axes=1)
    tak = read_raytraced(realisation, 66)
    tak_omega = hp.ud_grade(tak["omega"].astype(np.float64), NSIDE_CMB)
    del tak

    ell = np.arange(lmax + 1)
    ell_edges = np.unique(np.round(np.geomspace(10, lmax, 25)).astype(int))
    alm = lambda m: hp.map2alm(m, lmax=lmax, use_pixel_weights=True, datapath=os.environ.get("HEALPY_DATAPATH"))
    a_born = alm(born)
    cl_born = hp.alm2cl(a_born)
    out = {"nside": NSIDE_CMB, "lmax": lmax, "chi_source_mpc_h": CHI_CMB, "planes": N_SHELLS, "ell_edges": ell_edges.tolist()}
    for name, r in runs.items():
        a_k = alm(r["kappa"])
        e_b = hp.map2alm_spin([r["gamma1"], r["gamma2"]], 2, lmax=lmax)
        out[name] = {
            "kappa_over_born": _bands(ell_edges, ell, hp.alm2cl(a_k) / cl_born),
            "kappa_residual_over_born": _bands(ell_edges, ell, hp.alm2cl(a_k - a_born) / cl_born),
            "omega_cl": _bands(ell_edges, ell, hp.alm2cl(alm(r["omega"]))),
            "shear_B_cl": _bands(ell_edges, ell, hp.alm2cl(e_b[1])),
            "shear_E_cl": _bands(ell_edges, ell, hp.alm2cl(e_b[0])),
        }
    a_tw = alm(tak_omega)
    a_lw = alm(runs["lenslens"]["omega"])
    out["takahashi_omega_cl"] = _bands(ell_edges, ell, hp.alm2cl(a_tw))
    out["omega_cross_coeff_lenslens_takahashi"] = _bands(ell_edges, ell, hp.alm2cl(a_lw, a_tw) / np.sqrt(hp.alm2cl(a_lw) * hp.alm2cl(a_tw)))
    out["kappa_born_cl"] = _bands(ell_edges, ell, cl_born)
    (ROOT / "validation" / "results" / "raytrace_cmb.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# Tomographic samples
# ---------------------------------------------------------------------------

N_PLANES_TOMO = 30  # source planes zs1..zs30, to z = 2.94

SURVEYS = {
    # Euclid-like: Smail n(z) with z0 = 0.9 / sqrt(2), 10 equipopulated photometric bins with
    # Gaussian scatter 0.05 (1 + z), 30 galaxies arcmin^-2 in total, sigma_e = 0.21 per component.
    "euclid_like": dict(z0=0.9 / np.sqrt(2.0), alpha=2.0, beta=1.5, n_bins=10, zmax=2.5, n_eff=30.0,
                        sigma_e=0.21, fsky=0.36, sigma_z=0.05),
    # UNIONS-like: one bin with median redshift ~0.65, 7 galaxies arcmin^-2, 3500 deg^2.
    "unions_like": dict(z0=0.45, alpha=2.0, beta=1.5, n_bins=1, zmax=2.5, n_eff=7.0,
                        sigma_e=0.29, fsky=3500.0 / 41253.0, sigma_z=0.0),
}


def tomographic_plane_weights(survey: dict, z_planes: np.ndarray, z_cells: np.ndarray) -> np.ndarray:
    """`(B, 30)` fractions of each bin's sources in each source-plane cell (normalised per bin)."""
    from scipy.special import erf

    z = np.linspace(1e-4, survey["zmax"], 20001)
    nz = (z / survey["z0"]) ** survey["alpha"] * np.exp(-((z / survey["z0"]) ** survey["beta"]))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (nz[1:] + nz[:-1]) * np.diff(z))])
    edges = np.interp(np.linspace(0.0, cdf[-1], survey["n_bins"] + 1), cdf, z)
    weights = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if survey["sigma_z"] > 0:
            s = survey["sigma_z"] * (1.0 + z) * np.sqrt(2.0)
            sel = 0.5 * (erf((hi - z) / s) - erf((lo - z) / s))
        else:
            sel = ((z >= lo) & (z < hi)).astype(float)
        nb = nz * sel
        cb = np.concatenate([[0.0], np.cumsum(0.5 * (nb[1:] + nb[:-1]) * np.diff(z))])
        w = np.diff(np.interp(z_cells, z, cb))
        weights.append(w / w.sum())
    return np.asarray(weights)


def _tomography_geometry(realisation: int):
    chi, z_eff, h_over_h0, w_lens, edges, _ = geometry(shell_redshifts(realisation))
    chi_planes = np.arange(1, N_PLANES_TOMO + 1) * DCHI / D_H
    zz = np.linspace(0.0, 12.0, 200001)
    e = np.sqrt(OMEGA_M * (1.0 + zz) ** 3 + 1.0 - OMEGA_M)
    chi_z = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / e[1:] + 1.0 / e[:-1]) * np.diff(zz))])
    cells = np.concatenate([[0.0], chi_planes + 0.5 * DCHI / D_H])
    z_cells = np.interp(cells, chi_z, zz)
    return chi, z_eff, h_over_h0, w_lens, edges, chi_planes, z_cells


def stage_tracebins(realisation: int, nthreads: int) -> None:
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import raytrace

    shells = shells_memmap(realisation)
    chi, z_eff, h_over_h0, w_lens, _, chi_planes, z_cells = _tomography_geometry(realisation)
    n_used = int(np.searchsorted(chi, chi_planes.max()))
    out = WORK / f"r{realisation:03d}"
    for name, sv in SURVEYS.items():
        nb = tomographic_plane_weights(sv, chi_planes, z_cells)
        t0 = time.perf_counter()
        res = raytrace.raytrace(
            shells[:n_used], z_eff[:n_used], w_lens[:n_used], chi[:n_used], h_over_h0[:n_used], OMEGA_M, chi_planes,
            nz_weights=nb, lmax=LMAX_TRACE, epsilon=1e-6, nthreads=nthreads,
        )
        np.save(out / f"tracebins_{name}.npy", np.asarray(res.kappa))
        print(f"{name}: {nb.shape[0]} bins in {time.perf_counter() - t0:.0f} s, peak RSS {_rss_gb():.0f} GB", flush=True)


def stage_bins(realisation: int) -> None:
    import healpy as hp
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import lensing

    shells = shells_memmap(realisation)
    chi, z_eff, h_over_h0, w_lens, edges, chi_planes, z_cells = _tomography_geometry(realisation)
    w_point = np.asarray(lensing.born_weights(chi_planes, z_eff, w_lens, chi, h_over_h0, OMEGA_M, quadrature=False))
    w_quad = np.asarray(lensing.born_weights(chi_planes, z_eff, w_lens, chi, h_over_h0, OMEGA_M, chi_edges=edges))

    report = {"realisation": realisation, "surveys": {}}
    ell = np.arange(LMAX_SPEC + 1)
    band_edges = np.unique(np.round(np.geomspace(20, LMAX_SPEC, 21)).astype(int))
    for name, sv in SURVEYS.items():
        t0 = time.perf_counter()
        nb = tomographic_plane_weights(sv, chi_planes, z_cells)
        n_bins = nb.shape[0]
        maps = {"born_point": np.zeros((n_bins, NPIX)), "born_quad": np.zeros((n_bins, NPIX)),
                "takahashi": np.zeros((n_bins, NPIX))}
        wb_point, wb_quad = nb @ w_point, nb @ w_quad
        for j in range(N_SHELLS):
            if not (np.any(wb_point[:, j]) or np.any(wb_quad[:, j])):
                continue
            d = np.asarray(shells[j], dtype=np.float64)
            for b in range(n_bins):
                maps["born_point"][b] += wb_point[b, j] * d
                maps["born_quad"][b] += wb_quad[b, j] * d
        for i in range(N_PLANES_TOMO):
            if np.any(nb[:, i] > 0):
                k = read_raytraced(realisation, i + 1)["kappa"].astype(np.float64)
                for b in range(n_bins):
                    maps["takahashi"][b] += nb[b, i] * k
        traced = WORK / f"r{realisation:03d}" / f"tracebins_{name}.npy"
        if traced.exists():
            maps["narcissus_rt"] = np.load(traced)
        alms = {k: [_alm(m) for m in v] for k, v in maps.items()}
        del maps
        pairs = [(a, b) for a in range(n_bins) for b in range(a, n_bins)]
        cls = {k: np.array([hp.alm2cl(v[a], v[b]) for a, b in pairs]) for k, v in alms.items()}
        noise = sv["sigma_e"] ** 2 / (sv["n_eff"] / n_bins * (180.0 * 60.0 / np.pi) ** 2)
        full = np.zeros((n_bins, n_bins, ell.size))
        for (a, b), c in zip(pairs, cls["takahashi"]):
            full[a, b] = full[b, a] = c + (noise if a == b else 0.0)
        out = {"n_bins": n_bins, "plane_weights": nb.tolist(), "band_edges": band_edges.tolist(), "noise_cl": noise,
               "band_ratio": {}, "dchi2": {}}
        comparisons = [("born_point", "takahashi"), ("born_quad", "takahashi")]
        if "narcissus_rt" in cls:
            comparisons += [("born_point", "narcissus_rt"), ("born_quad", "narcissus_rt"), ("takahashi", "narcissus_rt")]
        for k, r in comparisons:
            delta = cls[k] - cls[r]
            label = f"{k}_vs_{r}"
            out["band_ratio"][label] = [[float(np.mean(cls[k][p][(ell >= lo) & (ell < hi)]) / np.mean(cls[r][p][(ell >= lo) & (ell < hi)]))
                                         for lo, hi in zip(band_edges[:-1], band_edges[1:])] for p in range(len(pairs))]
            for lmax_cut in (1500, 3000, 5000):
                chi2 = 0.0
                for lo, hi in zip(band_edges[:-1], band_edges[1:]):
                    hi = min(hi, lmax_cut + 1)
                    if lo >= hi:
                        continue
                    sel = slice(lo, hi)
                    nl = np.sum((2 * ell[sel] + 1) * sv["fsky"])
                    cbar = full[:, :, sel].mean(axis=-1)
                    cov = np.array([[cbar[a, c] * cbar[b, d] + cbar[a, d] * cbar[b, c] for c, d in pairs] for a, b in pairs]) / nl
                    dbar = delta[:, sel].mean(axis=-1)
                    chi2 += float(dbar @ np.linalg.solve(cov, dbar))
                out["dchi2"][f"{label}_lmax{lmax_cut}"] = chi2
        report["surveys"][name] = out
        print(f"{name}: {time.perf_counter() - t0:.0f} s, dchi2 {out['dchi2']}", flush=True)
        (ROOT / "validation" / "results" / "raytrace_tomography.json").write_text(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["born", "trace", "compare", "pm", "lognormal", "trueframe", "scatter", "theory", "cmb", "tracebins", "bins"])
    parser.add_argument("--realisation", type=int, default=0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--shells", default="pm_seed100")
    parser.add_argument("--realisations", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--lens-lens-only", action="store_true", help="trace with deflect_rays=False")
    parser.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = parser.parse_args()
    if args.stage == "born":
        stage_born(args.realisation)
    elif args.stage == "trace":
        stage_trace(args.realisation, args.nthreads, not args.lens_lens_only)
    elif args.stage == "compare":
        stage_compare(args.realisation)
    elif args.stage == "pm":
        stage_pm(args.seed)
    elif args.stage == "lognormal":
        stage_lognormal(args.seed, args.nthreads)
    elif args.stage == "trueframe":
        stage_trueframe(args.shells, args.nthreads)
    elif args.stage == "scatter":
        stage_scatter(args.realisations)
    elif args.stage == "theory":
        stage_theory()
    elif args.stage == "cmb":
        stage_cmb(args.realisation, args.nthreads)
    elif args.stage == "tracebins":
        stage_tracebins(args.realisation, args.nthreads)
    else:
        stage_bins(args.realisation)


if __name__ == "__main__":
    main()
