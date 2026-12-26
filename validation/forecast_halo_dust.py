"""What dust around galaxies does to 3x2pt number counts, supernova distances and colors.

The dust column follows the matter column with a fixed ratio (`narcissus.galaxies.dust`).
In the counts of a flux-limited lens sample it opposes magnification:

    delta_obs = b delta_g + 2 (alpha - 1) kappa - 0.4 ln(10) alpha A_r.

The forecast is for a generic survey (numbers below), not for a specific one. The data hold
dust, the model doesn't; the parameter shifts are the linear Fisher bias. Writes
`validation/results/halo_dust_forecast.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from narcissus.cosmology import theory  # noqa: E402
from narcissus.galaxies.dust import _RHO_CRIT, extinction_curve  # noqa: E402

AREA, N_SRC, SIGMA_E, ALPHA, LAM_R = 5000.0, 10.0, 0.26, 2.0, 0.64  # deg^2, arcmin^-2 (total), per component, slope, micron
LENS = [(0.2, 0.4, 1.5), (0.4, 0.55, 1.8), (0.55, 0.7, 1.8), (0.7, 0.85, 1.9), (0.85, 0.95, 2.3)]  # z range, bias
N_LENS = 0.15  # arcmin^-2 per bin
SOURCE_Z = [(0.35, 0.12), (0.55, 0.14), (0.8, 0.16), (1.1, 0.25)]
ELL = np.unique(np.geomspace(20, 2000, 25).astype(int))
LMAX_G = 500
AMPLITUDES = {  # assumed rest-frame A_V at 1 Mpc from massive galaxies [mmag]
    # Menard et al. (2010): 4.4 (1.1) mmag at 100 kpc / h and slope -0.86 (0.19), as quoted by McCleary et al.
    # (arXiv:2503.04098). It is observer-frame A_V; (1 + z)^-1.25 at their mean z = 0.36 moves it to the lens frame.
    "low": 0.2, "Menard et al. 2010": 0.58, "Menard et al. 2010 plus 1 sigma": 0.83,
}
COLUMN_1MPC = 3.6  # assumed matter column at that radius, Msun / pc^2

z = np.linspace(1e-3, 2.5, 600)


def cosmology(om, s8):
    return theory.Cosmology(omega_m=om, omega_b=0.049, h=0.6766, sigma_8=s8, A_s=None)


_POWER = {}


def power(cosmo, k, zz):
    """Halofit `P(k, z)` along paired `(k, z)`, from a table cached per cosmology."""
    kg, zg = np.geomspace(1e-4, 20, 300), np.linspace(0, 2.5, 26)
    key = (float(cosmo.omega_m), float(cosmo.sigma_8))
    if key not in _POWER:
        _POWER[key] = np.log(np.asarray(theory.nonlinear_matter_power(cosmo, jnp.asarray(kg), jnp.asarray(zg))))
    t, lk = _POWER[key], np.log(k)
    iz = np.clip(np.searchsorted(zg, zz) - 1, 0, len(zg) - 2); f = (zz - zg[iz]) / (zg[iz + 1] - zg[iz])
    lo, hi = (np.array([np.interp(x, np.log(kg), t[i + d]) for x, i in zip(lk, iz)]) for d in (0, 1))
    return np.exp(lo * (1 - f) + hi * f)


def spectra(p, gamma):
    """(9, 9, n_ell) spectra for parameters `p = (Omega_m, sigma_8, A_IA, b1..b5)` and dust ratio `gamma`."""
    om, s8, a_ia, *bias = p
    cosmo = cosmology(om, s8)
    chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z))); hz = 100 * float(cosmo.h) * np.asarray(theory.hubble_e(cosmo, jnp.asarray(z))) / theory.C_KMS
    lens_pref = 1.5 * om * (100 * float(cosmo.h) / theory.C_KMS) ** 2
    growth = np.asarray(theory.linear_growth(cosmo, jnp.asarray(z))); growth = growth / growth[0]
    column = _RHO_CRIT * float(cosmo.h) ** 2 * om * (1 + z) ** 2
    k_r = np.asarray(extinction_curve(LAM_R / (1 + z)))
    nz = [np.where((z > a) & (z < b), 1.0, 0.0) for a, b, _ in LENS] + [np.exp(-0.5 * ((z - m) / s) ** 2) for m, s in SOURCE_Z]
    W = []
    dchi = np.gradient(chi)
    for i, n in enumerate(nz):
        n = n / np.trapezoid(n, z); nchi = n * hz
        q = np.array([np.sum((nchi * (chi - x) / chi * dchi)[chi > x]) for x in chi]); behind = np.array([np.sum((nchi * dchi)[chi > x]) for x in chi])
        kap = lens_pref * (1 + z) * chi * q
        if i < len(LENS):
            W.append(bias[i] * nchi + 2 * (ALPHA - 1) * kap - 0.4 * np.log(10) * ALPHA * gamma * column * k_r * behind)
        else:
            ia = -a_ia * theory.C1_RHO_CRIT * om / growth
            W.append(kap + ia * nchi)
    W = np.array(W); out = np.zeros((len(W), len(W), len(ELL)))
    for j, el in enumerate(ELL):
        k = (el + 0.5) / chi; ok = (k < 20) & (k > 1e-4)
        P = power(cosmo, k[ok], z[ok])
        out[:, :, j] = np.einsum("az,bz,z->ab", W[:, ok], W[:, ok], P * (dchi / chi**2)[ok])
    return out


def fisher_bias(gammas):
    """Bias of Omega_m and S_8, and their errors, for each dust ratio."""
    p0 = np.array([0.31, 0.81, 0.5] + [b for *_, b in LENS]); steps = np.r_[0.005, 0.01, 0.1, np.full(5, 0.02)]
    c0 = spectra(p0, 0.0); n = len(c0); am2 = (np.pi / 10800) ** 2
    noise = np.diag(np.r_[np.full(5, am2 / N_LENS), np.full(4, SIGMA_E**2 * am2 / (N_SRC / 4))]); tot = c0 + noise[:, :, None]
    der = [(spectra(p0 + np.eye(len(p0))[i] * h, 0.0) - spectra(p0 - np.eye(len(p0))[i] * h, 0.0)) / (2 * h) for i, h in enumerate(steps)]
    shift = [spectra(p0, g) - c0 for g in gammas]
    d_ell = np.gradient(ELL.astype(float)); fsky = AREA / 41253.0
    out = {}
    for name, use in (("2x2pt", "g"), ("3x2pt", "all")):
        F = np.zeros((len(p0),) * 2); B = np.zeros((len(gammas), len(p0))); chi2 = np.zeros(len(gammas))
        for j, el in enumerate(ELL):
            pairs = [(a, b) for a in range(n) for b in range(a, n) if (a >= 5 or el <= LMAX_G) and (use == "all" or a < 5)]
            if not pairs:
                continue
            t = tot[:, :, j]; C = np.array([[t[a, c] * t[b, d] + t[a, d] * t[b, c] for c, d in pairs] for a, b in pairs]) / ((2 * el + 1) * d_ell[j] * fsky)
            pick = lambda m: np.array([m[a, b, j] for a, b in pairs])
            Ci = np.linalg.inv(C); D = np.array([pick(x) for x in der]); X = np.array([pick(x) for x in shift])
            F += D @ Ci @ D.T; B += X @ Ci @ D.T; chi2 += np.einsum("ij,jk,ik->i", X, Ci, X)
        cov = np.linalg.inv(F); dp = B @ cov; om, s8 = p0[:2]; r = (om / 0.3) ** 0.5; g = np.r_[0.5 * s8 * r / om, r, np.zeros(6)]
        out[name] = dict(sigma_S8=float((g @ cov @ g) ** 0.5), bias_S8=[float(x @ g) for x in dp], bias_Om=[float(x[0]) for x in dp], sigma_Om=float(cov[0, 0] ** 0.5), chi2=chi2.tolist())
    return out


def main():
    cosmo = cosmology(0.31, 0.81); names = list(AMPLITUDES); gammas = [v / 1000 / COLUMN_1MPC for v in AMPLITUDES.values()]
    res = dict(amplitudes_mmag=AMPLITUDES, av_per_sigma=dict(zip(names, gammas)))
    # dust against magnification in the counts, per unit of foreground mass
    da = lambda a: float(theory.comoving_distance(cosmo, jnp.asarray(a))) / (1 + a)
    res["dust_over_magnification"] = {}
    for zl, zs in ((0.25, 0.5), (0.3, 0.8), (0.5, 0.9), (0.26, 1.77)):
        dls = da(zs) - da(zl) * (1 + zl) / (1 + zs); sc = 1.66289e18 * da(zs) / (da(zl) * dls) / 1e12
        res["dust_over_magnification"][f"{zl}->{zs}"] = [float(-0.4 * np.log(10) * ALPHA * g * extinction_curve(LAM_R / (1 + zl)) * sc / (2 * (ALPHA - 1))) for g in gammas]
    res["fisher"] = fisher_bias(gammas)
    # mean extinction of a source at z_s when dust follows the mean matter density
    zz = np.linspace(0, 1, 2001); col = _RHO_CRIT * 0.6766**2 * 0.31 * (1 + zz) ** 2 * theory.C_KMS / (67.66 * np.asarray(theory.hubble_e(cosmo, jnp.asarray(zz))))
    res["mean"] = {}
    for zs in (0.1, 0.5, 1.0):
        m = zz <= zs; A = lambda lam_rest: float(np.trapezoid(col[m] * np.asarray(extinction_curve(lam_rest * (1 + zs) / (1 + zz[m]))), zz[m]))
        ab, av = A(0.44), A(0.55); av_rest = float(np.trapezoid(col[m], zz[m]))
        res["mean"][str(zs)] = [dict(A_V_restframe_dust=g * av_rest, A_B_of_supernova=g * ab, distance_modulus_after_colour_correction=g * (ab - 3.1 * (ab - av))) for g in gammas]
    Path("validation/results/halo_dust_forecast.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
