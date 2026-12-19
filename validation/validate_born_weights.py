"""Shell-discretisation bias of Born lensing weights, in the Limber approximation.

For a set of matter shells with windows W_i, the Born convergence is kappa = sum_i w_i delta_i,
where delta_i is the window-averaged overdensity. In Limber, shells overlap only where their
windows do, so the discrete convergence spectrum is exactly

    C_disc(l) = int dchi  g_eff(chi)^2  P(k = (l + 1/2) / chi, z) / chi^2,
    g_eff(chi) = sum_i w_i phi_i(chi),     phi_i = W_i(z) (dz/dchi) / int W_i dz,

to be compared with the continuum C(l) = int dchi g(chi)^2 P / chi^2 for the true kernel g.
Both use the same nonlinear CAMB P(k, z) of total matter, so the ratio isolates the
discretisation: where each scheme places the shell's mass and the source.

Weight schemes:
  point       GLASS / narcissus point weights (`quadrature=False`), with sources assigned
              to shells by window restriction (`glass.partition(..., method="restrict")`);
  point_nnls  same point weights with GLASS's default `glass.partition(..., method="nnls")`;
  quad        16-node truncated-support quadrature over the shell cells (`born_quadrature_weights`,
              the default) at the true source distances.

Shell windows: GLASS `linear_windows` (the GLASS default, and what UNIONS mocks use) and
`tophat_windows`. Sources: thin planes and Gaussian n(z) bins at z = 0.3, 0.5, 0.8, 1.2.
Shell thickness: 150 and 120 Mpc (plus 60 Mpc to show convergence).

Writes validation/results/born_weights_validation.json and docs/figures/born_weights_bias.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import camb
import glass
import jax
import jax.numpy as jnp
import matplotlib
from cosmology.compat.camb import Cosmology

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import lensing

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

Z_SRC = [0.3, 0.5, 0.8, 1.2]
DX = [150.0, 120.0, 60.0]
ELLS = np.unique(np.round(np.geomspace(20, 3000, 48)).astype(int))
BAND = (100, 2000)
ZMAX_SHELLS = 2.5


def setup():
    pars = camb.set_params(
        H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06, num_massive_neutrinos=1,
        omk=0.0, ns=0.9665, As=2.105e-9, tau=0.0561, halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    pk = camb.get_matter_power_interpolator(
        pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=100.0,
        zmax=ZMAX_SHELLS + 0.5, var1="delta_tot", var2="delta_tot",
    )
    return pars, bg, Cosmology(bg), pk


def main():
    pars, bg, cosmo, pk = setup()
    dh = float(cosmo.hubble_distance)
    om0 = float(cosmo.Omega_m0)
    h0c = 1.0 / dh  # H0 / c in 1/Mpc

    # Fine radial grid shared by every kernel [Mpc]
    chi_max = float(bg.comoving_radial_distance(ZMAX_SHELLS))
    chi = np.linspace(0.0, chi_max, 30001)[1:]
    z = np.asarray(bg.redshift_at_comoving_radial_distance(chi))
    dz_dchi = np.asarray(bg.hubble_parameter(z)) / 299792.458
    dchi = chi[1] - chi[0]

    # P(k, z)/chi^2 on (ell, chi); zero above the interpolator's kmax, for every scheme alike
    k = (ELLS[:, None] + 0.5) / chi[None, :]
    pk_grid = np.zeros_like(k)
    for a, ell in enumerate(ELLS):
        ka = (ell + 0.5) / chi
        ok = ka <= pk.kmax
        pk_grid[a, ok] = pk.P(z[ok], ka[ok], grid=False)
    p_over_chi2 = pk_grid / chi[None, :] ** 2

    def cl_of(g):  # g: (..., nchi) kernel in 1/Mpc
        return np.einsum("...c,lc->...l", g**2, p_over_chi2) * dchi

    def g_true(chi_s):  # continuum kernel for a source plane at chi_s [Mpc], (nsrc, nchi)
        chi_s = np.atleast_1d(chi_s)[:, None]
        return 1.5 * om0 * h0c**2 * (1 + z) * chi * np.clip(1 - chi / chi_s, 0.0, None)

    # Source bins: Gaussian n(z), sigma_z = 0.1 (1 + z)
    zs_grid = np.linspace(1e-3, ZMAX_SHELLS - 0.05, 1200)
    chis_grid = np.asarray(bg.comoving_radial_distance(zs_grid))
    nz = np.stack([np.exp(-0.5 * ((zs_grid - z0) / (0.1 * (1 + z0))) ** 2) for z0 in Z_SRC])
    nz /= np.trapezoid(nz, zs_grid, axis=-1)[:, None]
    nzw = nz * np.gradient(zs_grid)
    nzw /= nzw.sum(axis=-1, keepdims=True)
    cl_bins = cl_of(nzw @ g_true(chis_grid))

    out = {"z_src": Z_SRC, "ells": ELLS.tolist(), "band": BAND, "configs": {}}
    band = (ELLS >= BAND[0]) & (ELLS <= BAND[1])
    for windows in ["linear", "tophat"]:
        for dx in DX:
            zb = np.asarray(glass.distance_grid(cosmo, 0.0, ZMAX_SHELLS, dx=dx))
            shells = glass.linear_windows(zb) if windows == "linear" else glass.tophat_windows(zb)
            # phi_i(chi): window per unit chi, normalised as CAMB and GLASS normalise shell maps
            phi = np.stack([np.interp(z, s.za, s.wa, left=0.0, right=0.0) for s in shells])
            phi *= dz_dchi[None, :] / np.array([np.trapezoid(s.wa, s.za) for s in shells])[:, None]
            zeff = np.array([s.zeff for s in shells])
            w_lens = jnp.asarray([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
            chi_eff = jnp.asarray(np.asarray(bg.comoving_radial_distance(zeff)) / dh)
            hz = jnp.asarray(np.asarray(bg.hubble_parameter(zeff)) / float(pars.H0))

            def point(nzs):
                return np.asarray(
                    lensing.born_source_weights(
                        jnp.asarray(nzs), jnp.asarray(zeff), w_lens, chi_eff, hz, om0, quadrature=False
                    )
                )

            def quad(chis):
                return np.asarray(
                    lensing.born_quadrature_weights(
                        jnp.asarray(chis / dh), jnp.asarray(zeff), chi_eff, hz, om0
                    )
                )

            # Sources assigned to shells in proportion to the window at their redshift
            # (glass.partition with method="restrict"); see point_nnls for GLASS's default
            w_on_grid = np.stack([np.interp(zs_grid, s.za, s.wa, left=0.0, right=0.0) for s in shells])
            # Source planes on the shell plane nearest each target redshift, where GLASS puts them
            idx = [int(np.argmin(np.abs(zeff - z0))) for z0 in Z_SRC]
            chis_planes = np.asarray(bg.comoving_radial_distance(zeff[idx]))
            w = {
                ("point", "planes"): point(np.eye(len(shells))[idx]),
                ("quad", "planes"): quad(chis_planes),
                ("point", "bins"): point(nzw @ w_on_grid.T),
                ("point_nnls", "bins"): point(np.stack([glass.partition(zs_grid, f, shells) for f in nz])),
                ("quad", "bins"): nzw @ quad(chis_grid),
            }
            cl_ref = {"planes": cl_of(g_true(chis_planes)), "bins": cl_bins}

            cfg = {"windows": windows, "dx_mpc": dx, "n_shells": len(shells), "z_planes": zeff[idx].tolist()}
            for (scheme, kind), ws in w.items():
                ratio = cl_of(ws @ phi) / cl_ref[kind]
                cfg[f"{scheme}_{kind}_ratio_ell"] = ratio.tolist()
                cfg[f"{scheme}_{kind}_band"] = (np.mean(ratio[:, band], axis=-1) - 1.0).tolist()
            out["configs"][f"{windows}_{int(dx)}"] = cfg
            print(f"{windows:>6} dx={dx:5.0f} S={len(shells):3d}  "
                  + "  ".join(f"{sc}/{kd}: " + " ".join(f"{100 * v:+6.2f}" for v in cfg[f"{sc}_{kd}_band"])
                              for (sc, kd) in w), flush=True)

    (ROOT / "validation" / "results" / "born_weights_validation.json").write_text(json.dumps(out, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    series = [
        ("linear", "point", "linear windows, point weights"),
        ("linear", "quad", "linear windows, 16-node weights"),
        ("tophat", "point", "top-hat windows, point weights"),
        ("tophat", "quad", "top-hat windows, 16-node weights"),
    ]
    for ax, kind, title in [(axes[0], "planes", "Source planes"), (axes[1], "bins", r"Source bins, $\sigma_z = 0.1(1+z)$")]:
        for c, (windows, scheme, label) in enumerate(series):
            for dx, ls, mk in [(150.0, "-", "o"), (120.0, "--", "s")]:
                cfg = out["configs"][f"{windows}_{int(dx)}"]
                zx = cfg["z_planes"] if kind == "planes" else Z_SRC
                ax.plot(zx, 100 * np.array(cfg[f"{scheme}_{kind}_band"]), ls=ls, marker=mk, color=f"C{c}",
                        label=f"{label}, {int(dx)} Mpc" if kind == "planes" else None)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("source redshift")
        ax.set_title(title)
    axes[0].set_ylabel(rf"$C_\ell^{{\kappa\kappa}}$, shells over continuum $- 1$ [%]")
    fig.tight_layout()
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(ROOT / "docs" / "figures" / "born_weights_bias.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
