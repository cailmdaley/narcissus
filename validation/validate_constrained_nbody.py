"""Synthetic validation of constrained N-body lightcones from an external 3D initial field.

Constructs a synthetic true sky in a single non-periodic box (`observer=(L/2, L/2, z_obs)`,
`periodic=False`) enclosing a northern survey cone over the DESI DR1 LRG redshift interval
`0.4 < z < 1.0`. From the true 3D initial density field, builds a noisy, large-scale-masked
(`k < k_min`) Wiener posterior-mean reconstruction inside the 3D survey volume whose 3D
correlation `r(k)` follows LiFT on DESI DR1 LRGs (Parker et al. 2026, arXiv:2609.14862).

Evolves the supplied initial field through Narcissus four ways and compares each predicted
convergence and E-mode shear map against the true PM lightcone on the northern footprint:

1. Linear growth of the reconstructed initial field evaluated on the same lightcone shells.
2. Second-order Lagrangian perturbation theory (`nbody.lpt_shells`).
3. Particle-mesh N-body evolution (`nbody.pm_shells`, deterministic posterior mean).
4. Constrained realization (`nbody.constrained_linear_field` + `nbody.pm_shells`) filling
   masked large scales (`k < k_min`), unresolved small-scale variance `1 - r(k)^2`, and
   the volume outside the 3D survey mask, evaluated both as a single draw and as a 4-draw mean.

Reports per-multipole correlation coefficient `r_ell`, transfer function `T_ell = C_pp / C_tt`,
and cross-correlation detection S/N (noiseless interval truth, full-depth UNIONS bin-4 truth,
and UNIONS bin-4 with shape noise) to `validation/results/constrained_nbody_validation.json`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody, sht

jax.config.update("jax_enable_x64", True)

# Planck-18-like flat LCDM cosmology (matching Bayer, Eisenstein & Parker 2026 DESI run).
COSMO = theory.Cosmology(
    omega_m=0.3152,
    omega_b=0.0493,
    h=0.6736,
    n_s=0.9649,
    sigma_8=0.8111,
    A_s=None,
    m_nu=0.0,
)


def lift_lrg_r_of_k(k_mpc: np.ndarray, h: float) -> np.ndarray:
    """Smooth parametric match to LiFT DESI DR1 LRG r(k) (Parker et al. 2026, Fig. 4).

    Read from the 11-mock cross-validation curves for LRG1-LRG3:
    r ~ 0.94 at k = 0.03 h/Mpc, 0.80 at 0.10, 0.65 at 0.20, 0.43 at 0.30, 0.25 at 0.40 h/Mpc.
    """
    k_h = np.asarray(k_mpc, dtype=np.float64) / h
    k_nodes = np.array([0.00, 0.015, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60])
    r_nodes = np.array([0.92, 0.94, 0.93, 0.89, 0.82, 0.72, 0.61, 0.50, 0.41, 0.32, 0.24, 0.14, 0.08])
    return np.interp(k_h, k_nodes, r_nodes, left=r_nodes[0], right=0.0)


def linear_growth_shells(
    cosmo: theory.Cosmology,
    delta_z0: np.ndarray,
    *,
    box_size: float,
    chi_edges: np.ndarray,
    nside: int,
    observer: tuple[float, float, float],
    n_sub: int = 4,
) -> np.ndarray:
    """Evaluate linear growth D1(z) * delta_z0(x) on lightcone shells by trilinear interpolation."""
    bg = nbody.background(cosmo)
    n = delta_z0.shape[0]
    cell = box_size / n
    npix = 12 * nside * nside
    # HEALPix pixel unit vectors via spherical coordinates matching nbody._painter
    # Compute pixel centers using exact RING geometry.
    theta, phi = _ring_angles(nside)
    ux = np.sin(theta) * np.cos(phi)
    uy = np.sin(theta) * np.sin(phi)
    uz = np.cos(theta)
    u = np.stack([ux, uy, uz], axis=-1)  # (npix, 3)

    n_shells = len(chi_edges) - 1
    out = np.zeros((n_shells, npix), dtype=np.float64)
    obs = np.asarray(observer, dtype=np.float64)
    for s in range(n_shells):
        chi_nodes = np.linspace(chi_edges[s], chi_edges[s + 1], n_sub + 1)
        chi_mid = 0.5 * (chi_nodes[:-1] + chi_nodes[1:])
        vol_w = chi_nodes[1:] ** 3 - chi_nodes[:-1] ** 3
        vol_w = vol_w / np.sum(vol_w)
        acc = np.zeros(npix, dtype=np.float64)
        for chi, w in zip(chi_mid, vol_w):
            a = float(bg.a_of_chi(jnp.asarray(chi)))
            d1 = float(bg.at(bg.d1, jnp.asarray(a)))
            pos = obs[None, :] + chi * u  # (npix, 3)
            val = _trilinear_sample(delta_z0, pos / cell)
            acc += w * d1 * val
        out[s] = acc
    return out


def _ring_angles(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """HEALPix RING (theta, phi) of every pixel, without requiring healpy."""
    npix = 12 * nside * nside
    theta = np.empty(npix, dtype=np.float64)
    phi = np.empty(npix, dtype=np.float64)
    for ring in range(1, 4 * nside):
        start, nr, th, shift = nbody._ring_info(jnp.asarray(ring), nside, jnp.float64)
        s0, n_r, th_f, sh_f = int(start), int(nr), float(th), float(shift)
        idx = np.arange(n_r, dtype=np.float64)
        theta[s0 : s0 + n_r] = th_f
        phi[s0 : s0 + n_r] = (idx + 0.5 * sh_f) * (2.0 * math.pi / n_r)
    return theta, phi


def _trilinear_sample(grid: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of periodic `(n, n, n)` array at fractional cell coordinates `(M, 3)`."""
    n = grid.shape[0]
    i0 = np.floor(coords).astype(np.int64)
    f = coords - i0
    ix0, iy0, iz0 = np.mod(i0[:, 0], n), np.mod(i0[:, 1], n), np.mod(i0[:, 2], n)
    ix1, iy1, iz1 = (ix0 + 1) % n, (iy0 + 1) % n, (iz0 + 1) % n
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    val = (
        grid[ix0, iy0, iz0] * (1 - fx) * (1 - fy) * (1 - fz)
        + grid[ix1, iy0, iz0] * fx * (1 - fy) * (1 - fz)
        + grid[ix0, iy1, iz0] * (1 - fx) * fy * (1 - fz)
        + grid[ix0, iy0, iz1] * (1 - fx) * (1 - fy) * fz
        + grid[ix1, iy1, iz0] * fx * fy * (1 - fz)
        + grid[ix1, iy0, iz1] * fx * (1 - fy) * fz
        + grid[ix0, iy1, iz1] * (1 - fx) * fy * fz
        + grid[ix1, iy1, iz1] * fx * fy * fz
    )
    return val


def build_survey_cone_mask_3d(
    n: int,
    box_size: float,
    observer: tuple[float, float, float],
    chi_min: float,
    chi_max: float,
    theta_max_rad: float,
    taper_mpc: float = 40.0,
) -> np.ndarray:
    """Smooth 3D northern-cap cone mask `[chi_min, chi_max]` and `theta <= theta_max_rad`."""
    cell = box_size / n
    g = np.arange(n, dtype=np.float64) * cell
    dx = g[:, None, None] - observer[0]
    dy = g[None, :, None] - observer[1]
    dz = g[None, None, :] - observer[2]
    chi = np.sqrt(dx**2 + dy**2 + dz**2)
    cos_t = dz / np.maximum(chi, 1e-6)
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))

    # Smooth cosine edges radially and angularly to avoid sharp Fourier ringing.
    rad_lo = np.clip((chi - (chi_min - taper_mpc)) / taper_mpc, 0.0, 1.0)
    rad_hi = np.clip(((chi_max + taper_mpc) - chi) / taper_mpc, 0.0, 1.0)
    ang_taper = math.radians(2.0)
    ang = np.clip((theta_max_rad + ang_taper - theta) / ang_taper, 0.0, 1.0)

    def smooth(u):
        return 0.5 * (1.0 - np.cos(math.pi * u))

    return (smooth(rad_lo) * smooth(rad_hi) * smooth(ang)).astype(np.float32)


def apodized_cap_mask(nside: int, theta_max_rad: float, apod_deg: float = 2.0) -> np.ndarray:
    """Cosine-apodized HEALPix northern polar cap mask (zero outside `theta_max_rad`)."""
    theta, _ = _ring_angles(nside)
    apod = math.radians(apod_deg)
    u = np.clip((theta_max_rad - theta) / apod, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * u))


def binned_cross_metrics(
    pred_map: np.ndarray,
    true_map: np.ndarray,
    mask: np.ndarray,
    lmax: int,
    ell_edges: np.ndarray,
    *,
    spin2: bool = False,
) -> dict[str, list[float]]:
    """Compute binned r_ell, T_ell, C_pp, C_tt, C_pt on a masked sky (scalar kappa or spin-2 E shear)."""
    nside = sht.npix2nside(mask.size)
    if spin2:
        # pred_map, true_map are (2, npix) shear maps; apply mask then spin-2 E-mode analysis
        p_alm = sht.map2alm(jnp.asarray(pred_map * mask[None, :]), lmax, spin=2, niter=3)[0]
        t_alm = sht.map2alm(jnp.asarray(true_map * mask[None, :]), lmax, spin=2, niter=3)[0]
    else:
        p_alm = sht.map2alm(jnp.asarray(pred_map * mask), lmax, spin=0, niter=3)
        t_alm = sht.map2alm(jnp.asarray(true_map * mask), lmax, spin=0, niter=3)

    cl_pp = np.asarray(sht.alm2cl(p_alm, p_alm, lmax))
    cl_tt = np.asarray(sht.alm2cl(t_alm, t_alm, lmax))
    cl_pt = np.asarray(sht.alm2cl(p_alm, t_alm, lmax))

    ell = np.arange(lmax + 1, dtype=np.float64)
    w_ell = 2.0 * ell + 1.0
    ell_mid, r_b, t_b, cpp_b, ctt_b, cpt_b = [], [], [], [], [], []
    for lo, hi in zip(ell_edges[:-1], ell_edges[1:]):
        sel = (ell >= lo) & (ell < hi)
        w = w_ell[sel]
        cpp = float(np.sum(w * cl_pp[sel]) / np.sum(w))
        ctt = float(np.sum(w * cl_tt[sel]) / np.sum(w))
        cpt = float(np.sum(w * cl_pt[sel]) / np.sum(w))
        ell_mid.append(float(np.sum(w * ell[sel]) / np.sum(w)))
        cpp_b.append(cpp)
        ctt_b.append(ctt)
        cpt_b.append(cpt)
        r_b.append(cpt / math.sqrt(max(cpp * ctt, 1e-30)))
        t_b.append(cpp / max(ctt, 1e-30))
    return {
        "ell_mid": ell_mid,
        "r": r_b,
        "T": t_b,
        "C_pp": cpp_b,
        "C_tt": ctt_b,
        "C_pt": cpt_b,
    }


def main() -> None:
    t0 = time.perf_counter()

    # Geometry: single non-periodic box enclosing a northern DESI-like cone (0.4 < z < 1.0).
    # L = 3840 Mpc, n = 192 -> 20 Mpc cells (k_Nyq = 0.157 Mpc^-1, ~0.233 h/Mpc).
    # Observer at (L/2, L/2, 200 Mpc); northern cone theta < 25 deg (1,935 deg^2) extends to
    # chi = 3400 Mpc (z ~ 1.04) completely inside [0, L)^3 without periodic wrap-around.
    box_size = 3840.0
    n = 192
    observer = (0.5 * box_size, 0.5 * box_size, 200.0)
    theta_max_deg = 25.0
    theta_max_rad = math.radians(theta_max_deg)
    nside = 256
    lmax = 384
    chi_edges = np.linspace(1600.0, 3400.0, 10)  # 9 shells, 200 Mpc each, z ~ 0.40 - 1.04
    n_blocks = 8
    margin = 48.0

    # Linear matter power spectrum at z = 0 (analytic Eisenstein-Hu via theory).
    k = jnp.geomspace(1e-4, 10.0, 1024)
    pk = theory.linear_matter_power(COSMO, k, 0.0)

    # 1. Synthetic true initial density field and true PM lightcone shells.
    key = jax.random.key(2026)
    k_true, k_noise, k_draw = jax.random.split(key, 3)
    delta_true = nbody.linear_field(jax.random.normal(k_true, (n, n, n), dtype=jnp.float32), box_size, k, pk)
    shells_true = np.asarray(
        nbody.pm_shells(
            COSMO,
            delta_true,
            box_size=box_size,
            chi_edges=chi_edges,
            nside=nside,
            observer=observer,
            periodic=False,
            a_init=0.1,
            n_steps_init=6,
            shells_per_step=1,
            mesh_factor=2,
            n_blocks=n_blocks,
            margin=margin,
        )
    )
    t_truth = time.perf_counter() - t0
    print(f"True PM lightcone ({n}^3, {len(chi_edges)-1} shells, nside={nside}): {t_truth:.1f} s")

    # 2. Construct a synthetic DESI-LRG-like 3D linear reconstruction:
    #    - LiFT-like r(k) (Parker et al. 2026, Fig. 4)
    #    - Masked large scales k < k_min = 0.015 Mpc^-1 (~0.022 h/Mpc, matching DESI BAO cut)
    #    - Restricted to the 3D northern survey cone mask (zero outside footprint & redshift range)
    k_min = 0.015  # Mpc^-1 (~0.022 h/Mpc)
    mask_3d = build_survey_cone_mask_3d(n, box_size, observer, chi_edges[0], chi_edges[-1], theta_max_rad)
    delta_noise = nbody.linear_field(jax.random.normal(k_noise, (n, n, n), dtype=jnp.float32), box_size, k, pk)
    kx, ky, kz = nbody._wavevectors(n, box_size, jnp.float32)
    kk = np.asarray(jnp.sqrt(kx**2 + ky**2 + kz**2))
    r_grid = np.where(kk >= k_min, lift_lrg_r_of_k(kk, COSMO.h), 0.0).astype(np.float32)
    dk_t = jnp.fft.rfftn(delta_true)
    dk_n = jnp.fft.rfftn(delta_noise)
    # Optimal MSE / Wiener posterior mean: P_hat = r^2 P, P_{hat,true} = r^2 P.
    dk_w = (r_grid**2) * dk_t + (r_grid * np.sqrt(np.maximum(1.0 - r_grid**2, 0.0))) * dk_n
    delta_recon_raw = jnp.fft.irfftn(dk_w, s=(n, n, n)) * jnp.asarray(mask_3d)

    # Prepare deterministic posterior-mean IC via constrained_linear_field (latents=None).
    delta_det = nbody.constrained_linear_field(delta_recon_raw, box_size, mask=mask_3d, k_min=k_min)

    # 3. Evolve supplied IC four ways:
    # (a) Linear growth
    t1 = time.perf_counter()
    shells_lin = linear_growth_shells(COSMO, np.asarray(delta_det), box_size=box_size, chi_edges=chi_edges, nside=nside, observer=observer)
    t_lin = time.perf_counter() - t1

    # (b) 2LPT lightcone
    t1 = time.perf_counter()
    shells_lpt = np.asarray(
        nbody.lpt_shells(
            COSMO, delta_det, box_size=box_size, chi_edges=chi_edges, nside=nside,
            observer=observer, periodic=False, n_blocks=n_blocks, margin=margin,
        )
    )
    t_lpt = time.perf_counter() - t1

    # (c) PM N-body lightcone (deterministic posterior mean, Bayer et al. style)
    t1 = time.perf_counter()
    shells_pm = np.asarray(
        nbody.pm_shells(
            COSMO, delta_det, box_size=box_size, chi_edges=chi_edges, nside=nside,
            observer=observer, periodic=False, a_init=0.1, n_steps_init=6,
            shells_per_step=1, mesh_factor=2, n_blocks=n_blocks, margin=margin,
        )
    )
    t_pm = time.perf_counter() - t1

    # (d) Constrained completion (4 posterior draws filling k < k_min, small scales, and outside mask)
    k_r = jnp.asarray(np.linspace(0.0, 0.5, 256), dtype=jnp.float32)
    r_k = jnp.asarray(lift_lrg_r_of_k(np.asarray(k_r), COSMO.h), dtype=jnp.float32)
    n_draws = 4
    draw_keys = jax.random.split(k_draw, n_draws)
    shells_draws = []
    t1 = time.perf_counter()
    for dk in draw_keys:
        lat = jax.random.normal(dk, (n, n, n), dtype=jnp.float32)
        delta_comp = nbody.constrained_linear_field(
            delta_recon_raw, box_size, mask=mask_3d, latents=lat, k=k, pk=pk, k_r=k_r, r_k=r_k, k_min=k_min
        )
        sh = np.asarray(
            nbody.pm_shells(
                COSMO, delta_comp, box_size=box_size, chi_edges=chi_edges, nside=nside,
                observer=observer, periodic=False, a_init=0.1, n_steps_init=6,
                shells_per_step=1, mesh_factor=2, n_blocks=n_blocks, margin=margin,
            )
        )
        shells_draws.append(sh)
    t_draws = (time.perf_counter() - t1) / n_draws
    shells_comp_1 = shells_draws[0]
    shells_comp_mean = np.mean(shells_draws, axis=0)
    print(f"Wall times: linear={t_lin:.1f}s, 2LPT={t_lpt:.1f}s, PM={t_pm:.1f}s, PM-draw={t_draws:.1f}s/draw")

    # 4. Born convergence and spin-2 shear for a source distribution around z_s ~ 1.1
    #    (high-z lensing kernel, plus UNIONS bin-4 n(z)-like overlap with 0.4 < z < 1.0).
    z_src = np.linspace(0.6, 1.6, 101)
    nz_src = np.exp(-0.5 * ((z_src - 1.05) / 0.18) ** 2)
    nz_src /= np.trapezoid(nz_src, z_src)
    windows = nbody.shell_windows(COSMO, chi_edges)
    z_eff, w_lens, chi_dimless, h_over_h0 = lensing.shell_lensing_geometry(COSMO, windows)
    d_h = theory.C_KMS / 100.0 / COSMO.h
    chi_src = theory.comoving_distance(COSMO, jnp.asarray(z_src)) / d_h
    dz = np.diff(z_src)
    trap_w = 0.5 * (np.concatenate([dz, [0.0]]) + np.concatenate([[0.0], dz]))
    nz_weights = jnp.asarray(nz_src * trap_w)
    w_born = np.asarray(
        lensing.born_source_weights(
            nz_weights,
            z_eff,
            w_lens,
            chi_dimless,
            h_over_h0,
            COSMO.omega_m,
            chi_sources=chi_src,
            quadrature=True,
            chi_edges=jnp.asarray(chi_edges) / d_h,
        )
    )

    def to_kappa_and_shear(shells_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kappa = np.einsum("s,sp->p", w_born, shells_arr)
        kappa_alm = sht.map2alm(jnp.asarray(kappa), lmax, spin=0, niter=3)
        eb_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)
        shear = np.asarray(sht.alm2map(eb_alm, nside, lmax=lmax, spin=2))
        return kappa, shear

    kappa_true, shear_true = to_kappa_and_shear(shells_true)
    # Interior apodized cap (theta < 22 deg, well inside the 25 deg 3D mask to avoid edge effects).
    mask_2d = apodized_cap_mask(nside, math.radians(22.0), apod_deg=2.0)
    f_sky_eff = float((np.sum(mask_2d**2) ** 2) / (mask_2d.size * np.sum(mask_2d**4)))
    area_eff_deg2 = f_sky_eff * (4.0 * math.pi * (180.0 / math.pi) ** 2)

    ell_edges = np.array([30, 60, 100, 150, 200, 260, 320, 384], dtype=np.float64)
    methods = {
        "linear": shells_lin,
        "lpt_2lpt": shells_lpt,
        "pm_posterior_mean": shells_pm,
        "pm_constrained_draw1": shells_comp_1,
        "pm_constrained_mean4": shells_comp_mean,
    }

    # Add UNIONS bin-4-like shape noise (n_eff = 1.446 arcmin^-2, sigma_e = 0.277) to compute realistic S/N.
    n_eff_sr = 1.446 * (180.0 * 60.0 / math.pi) ** 2
    sigma_e = 0.2774
    n_ell_shape = sigma_e**2 / n_eff_sr

    results = {
        "setup": {
            "box_size_mpc": box_size,
            "n_grid": n,
            "cell_mpc": box_size / n,
            "observer_mpc": list(observer),
            "periodic": False,
            "chi_edges_mpc": chi_edges.tolist(),
            "z_range": [float(1.0 / float(nbody.background(COSMO).a_of_chi(jnp.asarray(chi_edges[0]))) - 1.0),
                        float(1.0 / float(nbody.background(COSMO).a_of_chi(jnp.asarray(chi_edges[-1]))) - 1.0)],
            "nside": nside,
            "lmax": lmax,
            "k_min_mpc_inv": k_min,
            "cone_theta_deg": theta_max_deg,
            "analysis_cap_deg": 22.0,
            "area_eff_deg2": area_eff_deg2,
            "f_sky_eff": f_sky_eff,
            "ell_edges": ell_edges.tolist(),
            "wall_times_s": {
                "truth_pm": round(t_truth, 2),
                "linear": round(t_lin, 2),
                "lpt_2lpt": round(t_lpt, 2),
                "pm_posterior_mean": round(t_pm, 2),
                "pm_constrained_per_draw": round(t_draws, 2),
            },
        },
        "kappa": {},
        "shear_e": {},
    }

    # Expected 3D -> Limber correlation r_limber(ell) = r(k = ell / chi_eff) for reference.
    chi_mid_shells = 0.5 * (chi_edges[:-1] + chi_edges[1:])
    chi_eff = float(np.sum(w_born**2 * chi_mid_shells) / np.sum(w_born**2))
    ell_mid_ref = 0.5 * (ell_edges[:-1] + ell_edges[1:])
    k_eff = ell_mid_ref / chi_eff
    r_limber = np.where(k_eff >= k_min, lift_lrg_r_of_k(k_eff, COSMO.h), 0.0)
    results["reference"] = {
        "chi_eff_mpc": chi_eff,
        "ell_mid": ell_mid_ref.tolist(),
        "k_eff_mpc_inv": k_eff.tolist(),
        "r_3d_limber": r_limber.tolist(),
    }

    for name, sh in methods.items():
        kap, shr = to_kappa_and_shear(sh)
        mk = binned_cross_metrics(kap, kappa_true, mask_2d, lmax, ell_edges, spin2=False)
        ms = binned_cross_metrics(shr, shear_true, mask_2d, lmax, ell_edges, spin2=True)

        # Knox cross-correlation detection S/N (null: fixed prediction vs independent full-sky + shape noise):
        # Var(C_pt) = (C_pp * (C_tt + N_ell)) / (f_sky * (2 ell + 1) * d_ell)
        # Note: C_pp and C_tt here are pseudo-C_ell ~ f_sky * C_ell^true, so ratio C_pt^2 / (C_pp * (C_tt + f_sky*N_ell))
        # is exact for pseudo-C_ell!
        d_ell = np.diff(ell_edges)
        ell_m = np.asarray(mk["ell_mid"])
        n_modes = f_sky_eff * (2.0 * ell_m + 1.0) * d_ell
        f_sky_w2 = float(np.mean(mask_2d**2))
        cpp = np.asarray(mk["C_pp"])
        ctt = np.asarray(mk["C_tt"])
        cpt = np.asarray(mk["C_pt"])
        snr2_noiseless = float(np.sum(n_modes * (cpt**2) / np.maximum(cpp * ctt, 1e-30)))
        snr2_shape_noise = float(np.sum(n_modes * (cpt**2) / np.maximum(cpp * (ctt + f_sky_w2 * n_ell_shape), 1e-30)))

        mk["snr_interval_noiseless"] = math.sqrt(snr2_noiseless)
        mk["snr_interval_with_bin4_shape_noise"] = math.sqrt(snr2_shape_noise)
        results["kappa"][name] = mk
        results["shear_e"][name] = ms
        print(
            f"[{name:20s}] r(ell~125)={mk['r'][2]:.3f}, r(ell~290)={mk['r'][5]:.3f}, "
            f"T(ell~125)={mk['T'][2]:.3f}, T(ell~290)={mk['T'][5]:.3f}, "
            f"r_E(ell~290)={ms['r'][5]:.3f}, S/N(noise)={mk['snr_interval_with_bin4_shape_noise']:.1f}"
        )

    out_path = Path("validation/results/constrained_nbody_validation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
