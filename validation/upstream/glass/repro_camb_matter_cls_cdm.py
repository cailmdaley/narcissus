"""Minimal standalone reproducer for glass.ext.camb.matter_cls returning CDM-only shells.

`glass.ext.camb.matter_cls` calls CAMB with `SplinedSourceWindow(source_type="counts")`
and `counts_density=True`, which projects synchronous-gauge CDM overdensity (`clxc` /
`delta_cdm`) rather than total matter (`delta_tot`). When those shells are lensed with
total `Omega_m`, shear power sits high by ~+1.1% to +1.7% for sum(m_nu) = 0.06 eV
(neutrino fraction + baryon lag), and by ~+0.2% to +0.7% even for massless neutrinos.

Also checks whether a linear-only bias ratio `sqrt(P_tot_lin / P_cdm_lin)` (as in
open PR glass-dev/glass.ext.camb#23) matches the nonlinear ratio `sqrt(P_tot_nl / P_cdm_nl)`
under HMCode2020 with and without AGN feedback.
"""

from __future__ import annotations

import importlib.metadata

import camb
import glass
import glass.ext.camb
import numpy as np
from camb import model


def limber_shell_cl(pk_interp, cosmo_res, za: np.ndarray, wa: np.ndarray, ells: np.ndarray) -> np.ndarray:
    """Limber projection C_l = int dz (H(z)/c) * (W(z)/chi(z))^2 * P((l+0.5)/chi(z), z)."""
    norm = np.trapezoid(wa, za)
    w_norm = wa / norm
    chi = cosmo_res.comoving_radial_distance(za)
    # dchi/dz = c / H(z) in Mpc
    h_over_c = cosmo_res.h_of_z(za)  # 1/Mpc in CAMB
    # Restrict to chi > 0
    mask = chi > 0.0
    z_m, w_m, chi_m, hc_m = za[mask], w_norm[mask], chi[mask], h_over_c[mask]
    out = np.empty(len(ells), dtype=np.float64)
    for i, ell in enumerate(ells):
        k = (ell + 0.5) / chi_m
        p_vals = pk_interp.P(z_m, k, grid=False)
        integrand = hc_m * (w_m / chi_m) ** 2 * p_vals
        out[i] = np.trapezoid(integrand, z_m)
    return out


def make_pars(mnu: float, nl_model: str = "mead2020") -> camb.CAMBparams:
    h = 0.6766
    om_m = 0.30966
    om_b = 0.04897
    om_nu = mnu / 93.14 / (h**2) if mnu > 0 else 0.0
    om_c = om_m - om_b - om_nu
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=100.0 * h,
        ombh2=om_b * h**2,
        omch2=om_c * h**2,
        mnu=mnu,
        num_massive_neutrinos=1 if mnu > 0 else 0,
        omk=0.0,
    )
    pars.InitPower.set_params(As=2.1e-9, ns=0.9665)
    pars.NonLinear = model.NonLinear_pk
    if nl_model == "mead2020_feedback":
        pars.NonLinearModel.set_params(halofit_version="mead2020_feedback", HMCode_logT_AGN=7.8)
    else:
        pars.NonLinearModel.set_params(halofit_version=nl_model)
    return pars


def main() -> None:
    print(
        f"glass={glass.__version__} "
        f"glass.ext.camb={importlib.metadata.version('glass.ext.camb')} "
        f"camb={camb.__version__}"
    )

    lmax = 1800
    ells_band = np.arange(800, 1801)

    for mnu in (0.06, 0.0):
        pars = make_pars(mnu=mnu, nl_model="mead2020_feedback")
        res_bg = camb.get_background(pars)

        # Two Gaussian windows at z = 0.5 and z = 2.0 (sigma_z = 0.05)
        windows = []
        for z0 in (0.5, 2.0):
            za = np.linspace(z0 - 0.2, z0 + 0.2, 201)
            wa = np.exp(-0.5 * ((za - z0) / 0.05) ** 2)
            windows.append(glass.RadialWindow(za, wa, z0))

        cls_list = glass.ext.camb.matter_cls(pars, lmax, windows, limber=True)
        # Lower-triangular ordering: [W0xW0, W1xW1, W1xW0]
        cl_autos = [cls_list[0], cls_list[1]]

        pk_tot = camb.get_matter_power_interpolator(
            pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=2.5,
            var1="delta_tot", var2="delta_tot",
        )
        pk_nonu = camb.get_matter_power_interpolator(
            pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=2.5,
            var1="delta_nonu", var2="delta_nonu",
        )
        pk_cdm = camb.get_matter_power_interpolator(
            pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=2.5,
            var1="delta_cdm", var2="delta_cdm",
        )

        print(f"\n--- sum(m_nu) = {mnu:.2f} eV (HMCode2020_feedback, mean over ell in [800, 1800]) ---")
        print(f"{'z':>5s} {'glass/tot':>11s} {'glass/nonu':>11s} {'glass/cdm':>11s}")
        for w, cl_g in zip(windows, cl_autos):
            cl_tot = limber_shell_cl(pk_tot, res_bg, w.za, w.wa, ells_band)
            cl_nonu = limber_shell_cl(pk_nonu, res_bg, w.za, w.wa, ells_band)
            cl_cdm = limber_shell_cl(pk_cdm, res_bg, w.za, w.wa, ells_band)
            g = cl_g[ells_band]
            print(
                f"{w.zeff:5.2f} {np.mean(g / cl_tot):11.5f} "
                f"{np.mean(g / cl_nonu):11.5f} {np.mean(g / cl_cdm):11.5f}"
            )

        if mnu > 0:
            # Check PR #23 assumption: does P_tot/P_cdm cancel nonlinear boost?
            pk_tot_lin = camb.get_matter_power_interpolator(
                pars, nonlinear=False, hubble_units=False, k_hunit=False, kmax=20.0, zmax=2.5,
                var1="delta_tot", var2="delta_tot",
            )
            pk_cdm_lin = camb.get_matter_power_interpolator(
                pars, nonlinear=False, hubble_units=False, k_hunit=False, kmax=20.0, zmax=2.5,
                var1="delta_cdm", var2="delta_cdm",
            )
            k_test = np.geomspace(1e-3, 10.0, 50)
            r_nl = pk_tot.P(0.5, k_test) / pk_cdm.P(0.5, k_test)
            r_lin = pk_tot_lin.P(0.5, k_test) / pk_cdm_lin.P(0.5, k_test)
            max_diff = float(np.max(np.abs(r_nl / r_lin - 1.0)))
            print(f"  PR #23 check: max |(P_tot/P_cdm)_nl / (P_tot/P_cdm)_lin - 1| at z=0.5, k in [1e-3, 10]: {max_diff:.3e}")


if __name__ == "__main__":
    main()
