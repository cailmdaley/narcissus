"""Standalone reproducer comparing GLASS point-sampled Born weights vs 16-node GL quadrature.

GLASS's `MultiPlaneConvergence` / `multi_plane_matrix` evaluates the Born lensing
kernel at each shell's effective redshift `z_eff` with a strictly lower-triangular
matrix (zero diagonal: no intra-shell self-lensing), following Tessore et al. (2023),
Eqs. 43-46.

In the Limber approximation, a discrete shell sum `kappa = sum_i w_i delta_i` has
effective lensing kernel `g_eff(chi) = sum_i w_i phi_i(chi)`, where
`phi_i(chi) = W_i(z) (dz/dchi) / int W_i(z) dz` is the normalised shell window per
unit comoving distance. Comparing `C_l[g_eff]` against the continuum kernel `C_l[g_true]`
on the same nonlinear CAMB total-matter `P(k, z)` isolates the weight discretisation
error on 150 Mpc shells (both `tophat_windows` and `linear_windows`).
"""

from __future__ import annotations

import camb
import glass
import numpy as np
from cosmology.compat.camb import Cosmology as CambCosmology


def gl16_born_weights(
    chi_edges: np.ndarray,
    z_of_chi,
    chi_s: float,
    om_m: float,
    hubble_dist: float,
) -> np.ndarray:
    """16-node Gauss-Legendre Born weight per cell `[chi_lo, min(chi_hi, chi_s)]`."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    n_shells = len(chi_edges) - 1
    out = np.zeros(n_shells, dtype=np.float64)
    for i in range(n_shells):
        a = chi_edges[i]
        b = min(chi_edges[i + 1], chi_s)
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        chi = mid + half * nodes
        z = z_of_chi(chi)
        kernel = 1.5 * om_m * (1.0 + z) * (chi / hubble_dist) * (1.0 - chi / chi_s)
        out[i] = float(np.sum(weights * kernel) * (half / hubble_dist))
    return out


def main() -> None:
    print(f"glass={glass.__version__} camb={camb.__version__}")
    pars = camb.set_params(
        H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06, num_massive_neutrinos=1,
        omk=0.0, ns=0.9665, As=2.105e-9, tau=0.0561, halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    cosmo = CambCosmology(bg)
    om_m = float(cosmo.Omega_m0)
    dh = float(cosmo.hubble_distance)
    h0c = 1.0 / dh

    zmax = 2.0
    pk = camb.get_matter_power_interpolator(
        pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=50.0,
        zmax=zmax + 0.2, var1="delta_tot", var2="delta_tot",
    )

    # Shared fine comoving-distance grid [Mpc]
    chi_max = float(bg.comoving_radial_distance(zmax))
    chi = np.linspace(0.0, chi_max, 12001)[1:]
    z = np.asarray(bg.redshift_at_comoving_radial_distance(chi), dtype=np.float64)
    dz_dchi = np.asarray(bg.hubble_parameter(z), dtype=np.float64) / 299792.458
    dchi = chi[1] - chi[0]
    z_of_chi = lambda c: np.interp(c, chi, z)

    ells = np.unique(np.round(np.geomspace(100, 2000, 24)).astype(int))
    p_over_chi2 = np.zeros((len(ells), len(chi)), dtype=np.float64)
    for a, ell in enumerate(ells):
        ka = (ell + 0.5) / chi
        ok = ka <= pk.kmax
        p_over_chi2[a, ok] = pk.P(z[ok], ka[ok], grid=False) / (chi[ok] ** 2)

    def cl_of(g):
        return (g ** 2) @ p_over_chi2.T * dchi

    def g_true(chi_s):
        return 1.5 * om_m * (h0c ** 2) * (1.0 + z) * chi * np.clip(1.0 - chi / chi_s, 0.0, None)

    zb = np.asarray(glass.distance_grid(cosmo, 0.0, zmax, dx=150.0), dtype=np.float64)
    chi_edges = np.asarray(bg.comoving_radial_distance(zb), dtype=np.float64)

    for win_name, make_win in (("tophat_windows", glass.tophat_windows), ("linear_windows", glass.linear_windows)):
        shells = make_win(zb)
        mat = np.asarray(glass.multi_plane_matrix(shells, cosmo), dtype=np.float64)
        phi = np.stack([np.interp(z, s.za, s.wa, left=0.0, right=0.0) for s in shells])
        phi *= dz_dchi[None, :] / np.array([np.trapezoid(s.wa, s.za) for s in shells])[:, None]

        # For linear_windows (S = len(zb) - 2 interior vertices), build Voronoi cell edges around zeff
        if win_name == "tophat_windows":
            cell_edges = chi_edges
        else:
            zeff = np.array([s.zeff for s in shells])
            chi_eff = np.asarray(bg.comoving_radial_distance(zeff), dtype=np.float64)
            cell_edges = np.concatenate([[0.0], 0.5 * (chi_eff[:-1] + chi_eff[1:]), [chi_edges[-1]]])

        print(f"\n=== {win_name} (dx=150 Mpc, S={len(shells)}, max|diag(multi_plane_matrix)|={np.max(np.abs(np.diag(mat))):.1e}) ===")
        print(f"{'z_src':>6s} {'GLASS/cont':>12s} {'GL16/cont':>12s} {'GLASS_bias':>11s} {'GL16_bias':>11s}")

        zs_grid = np.linspace(1e-3, zmax - 0.05, 600)
        chis_grid = np.asarray(bg.comoving_radial_distance(zs_grid), dtype=np.float64)
        for z0 in (0.30, 0.50, 0.80, 1.20):
            nz = np.exp(-0.5 * ((zs_grid - z0) / (0.1 * (1.0 + z0))) ** 2)
            nz /= np.trapezoid(nz, zs_grid)
            dz_w = np.gradient(zs_grid) * nz
            dz_w /= dz_w.sum()

            # Continuum reference kernel
            g_ref = np.sum(dz_w[:, None] * np.stack([g_true(cs) for cs in chis_grid]), axis=0)
            cl_ref = cl_of(g_ref)

            # GLASS default: glass.partition(method="nnls") + glass.multi_plane_weights
            nz_sh = np.asarray(glass.partition(zs_grid, nz, shells), dtype=np.float64)
            w_glass = np.asarray(glass.multi_plane_weights(nz_sh, shells, cosmo), dtype=np.float64)
            cl_glass = cl_of(w_glass @ phi)

            # 16-node truncated-support GL quadrature
            w_gl16 = np.sum(
                dz_w[:, None] * np.stack([gl16_born_weights(cell_edges, z_of_chi, float(cs), om_m, dh) for cs in chis_grid]),
                axis=0,
            )
            cl_gl16 = cl_of(w_gl16 @ phi)

            rg = float(np.mean(cl_glass / cl_ref))
            rq = float(np.mean(cl_gl16 / cl_ref))
            print(f"{z0:6.2f} {rg:12.5f} {rq:12.5f} {(rg - 1)*100:+10.2f}% {(rq - 1)*100:+10.2f}%")


if __name__ == "__main__":
    main()
