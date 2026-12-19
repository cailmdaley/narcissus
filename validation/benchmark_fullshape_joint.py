#!/usr/bin/env python3
"""Joint 3D full-shape x 2D lensing degeneracy-breaking benchmark.

Fisher and MCMC constraints from 3D clustering alone, galaxy-galaxy lensing (DeltaSigma)
and 3x2pt alone, and their combination, in three regimes:
  - Spec-z DESI-like (z=0.51, sigma_NMAD=0)
  - High-z precise photo-z (z=0.70, sigma_NMAD=0.01, f_out=0.02)
  - Low-z LSx SPHEREx x Legacy Surveys (z=0.30, sigma_NMAD=0.008, f_out=0.02)
All inputs are synthetic forecasts. The fit to real DESI DR1 LRGs is `validation/fit_desi_dr1_lrg.py`.

    sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=01:00:00 \
        validation/slurm/run.sh python validation/benchmark_fullshape_joint.py

Writes `validation/results/fullshape_joint.json` and `docs/figures/fullshape_joint_contours.png`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.patches import Ellipse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology.theory import Cosmology, comoving_distance
from narcissus.fullshape import joint

# ---------------------------------------------------------------------------
# Joint 3D x 2D degeneracy-breaking forecast across 3 regimes
# ---------------------------------------------------------------------------


def _gaussian_nz(z: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    nz = np.exp(-0.5 * ((z - mean) / sigma) ** 2)
    return nz / np.trapezoid(nz, z)


def run_joint_regime_benchmark(
    name: str,
    *,
    z_eff: float,
    sigma_z0: float,
    f_out: float,
    b1_fid: float,
    v_3d: float,
    area_deg2: float,
    l_par_mpc: float,
    nbar_3d: float,
    n_src_arcmin2: float,
    z_src_mean: float,
    run_mcmc: bool = True,
) -> dict[str, object]:
    """Run Fisher (+ optional MCMC) degeneracy-breaking comparison for one survey regime."""
    cosmo_fid = Cosmology(
        omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06
    )
    k_bins = np.linspace(0.02, 0.20, 19)
    dk = float(k_bins[1] - k_bins[0])
    R_bins = np.geomspace(1.5, 45.0, 12)
    z_src = np.linspace(0.05, 2.0, 96)
    nz_src = _gaussian_nz(z_src, z_src_mean, 0.22)

    fid_params = joint.JointParams(
        cosmo=cosmo_fid,
        bias=joint.GalaxyBiasParams.coevolution(b1=b1_fid, b2=0.3, sigma_v=3.5),
        ia=joint.IntrinsicAlignmentParams(A_IA=0.5, eta_IA=0.0),
        photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out, kernel="gaussian"),
    )

    chi_l = float(comoving_distance(cosmo_fid, z_eff))
    v_ov = min(v_3d, area_deg2 * (math.pi / 180.0) ** 2 * chi_l**2 * l_par_mpc)

    cov_3d = joint.cov_pk_multipoles_3d(
        fid_params, k_bins, dk, z_eff, nbar_3d=nbar_3d, v_eff=v_3d, ells=(0, 2)
    )
    cov_2d = joint.cov_delta_sigma(
        fid_params,
        R_bins,
        z_eff,
        z_src,
        nz_src,
        area_deg2=area_deg2,
        l_par_mpc=l_par_mpc,
        nbar_lens_3d=nbar_3d,
        n_src_arcmin2=n_src_arcmin2,
    )
    cov_cross = joint.cov_cross_pk3d_delta_sigma(
        fid_params, k_bins, dk, R_bins, z_eff, v_3d=v_3d, v_ov=v_ov, nbar_3d=nbar_3d, ells=(0, 2)
    )
    cov_joint = joint.assemble_joint_covariance(cov_3d, cov_2d, cov_cross)
    cov_joint_nocross = joint.assemble_joint_covariance(cov_3d, cov_2d, None)

    # Free parameters: (omega_m, sigma_8, b1, b2, sigma_v)
    param_names = ("omega_m", "sigma_8", "b1", "b2", "sigma_v")
    theta_fid = np.array([0.315, 0.811, b1_fid, 0.3, 3.5])
    prior_sigma = np.array([0.08, 0.20, 1.0, 1.5, 3.0])

    def _unpack(theta):
        om, s8, b1, b2, sv = theta
        return joint.JointParams(
            cosmo=Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams.coevolution(b1=b1, b2=b2, sigma_v=sv),
            ia=joint.IntrinsicAlignmentParams(A_IA=0.5, eta_IA=0.0),
            photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out, kernel="gaussian"),
        )

    def _m3d(theta):
        pk = joint.pk_multipoles_3d(_unpack(theta), jnp.asarray(k_bins), z_eff, fiducial_cosmo=cosmo_fid, ells=(0, 2))
        return jnp.concatenate([pk[0], pk[2]])

    def _m2d(theta):
        return joint.delta_sigma(_unpack(theta), R_bins, z_eff)

    def _mjoint(theta):
        return jnp.concatenate([_m3d(theta), _m2d(theta)])

    f_3d, _ = joint.fisher_matrix(_m3d, theta_fid, cov_3d, prior_sigma=prior_sigma)
    f_2d, _ = joint.fisher_matrix(_m2d, theta_fid, cov_2d, prior_sigma=prior_sigma)
    f_jt, _ = joint.fisher_matrix(_mjoint, theta_fid, cov_joint, prior_sigma=prior_sigma)
    f_jt_nc, _ = joint.fisher_matrix(_mjoint, theta_fid, cov_joint_nocross, prior_sigma=prior_sigma)

    sig_3d, covp_3d = joint.marginalized_errors(f_3d)
    sig_2d, covp_2d = joint.marginalized_errors(f_2d)
    sig_jt, covp_jt = joint.marginalized_errors(f_jt)
    sig_jt_nc, _ = joint.marginalized_errors(f_jt_nc)

    # Derived S_8 = sigma_8 * (omega_m / 0.3)^0.5 error via linear error propagation
    om0, s80 = theta_fid[0], theta_fid[1]
    grad_s8 = np.array([
        0.5 * s80 * ((om0 / 0.3) ** -0.5) / 0.3,
        (om0 / 0.3) ** 0.5,
        0.0,
        0.0,
        0.0,
    ])
    s8_err = {
        "3d_only": float(np.sqrt(grad_s8 @ covp_3d @ grad_s8)),
        "2d_only": float(np.sqrt(grad_s8 @ covp_2d @ grad_s8)),
        "joint": float(np.sqrt(grad_s8 @ covp_jt @ grad_s8)),
    }

    # Max 3D x 2D cross-correlation magnitude
    d_std = np.sqrt(np.diag(cov_joint))
    corr_mat = cov_joint / np.outer(d_std, d_std)
    n3 = cov_3d.shape[0]
    max_abs_rho = float(np.max(np.abs(corr_mat[:n3, n3:])))

    mcmc_summary = None
    if run_mcmc:
        data_jt = np.asarray(_mjoint(jnp.asarray(theta_fid)), dtype=np.float64)
        spec = joint.ParameterSpec(
            names=param_names,
            fiducial=theta_fid,
            unpack_fn=_unpack,
            prior_sigma=prior_sigma,
            bounds=((0.15, 0.50), (0.50, 1.20), (0.5, 4.0), (-3.0, 4.0), (0.0, 15.0)),
        )
        mcmc_res = joint.run_mh_mcmc(
            _mjoint, data_jt, cov_joint, spec, proposal_cov=covp_jt, n_steps=3000, burn_in=600, seed=42
        )
        mcmc_summary = {
            "mean": mcmc_res["mean"].tolist(),
            "std": mcmc_res["std"].tolist(),
            "acceptance_rate": float(mcmc_res["acceptance_rate"]),
        }

    return {
        "name": name,
        "z_eff": z_eff,
        "sigma_z0": sigma_z0,
        "f_out": f_out,
        "param_names": list(param_names),
        "theta_fid": theta_fid.tolist(),
        "sigma_3d": sig_3d.tolist(),
        "sigma_2d": sig_2d.tolist(),
        "sigma_joint": sig_jt.tolist(),
        "sigma_joint_no_crosscov": sig_jt_nc.tolist(),
        "cov_3d_param": covp_3d.tolist(),
        "cov_2d_param": covp_2d.tolist(),
        "cov_joint_param": covp_jt.tolist(),
        "sigma_S8": s8_err,
        "max_abs_3d2d_corr": max_abs_rho,
        "corr_3d2d_block": corr_mat[:n3, n3:].tolist(),
        "k_bins": k_bins.tolist(),
        "R_bins": R_bins.tolist(),
        "mcmc": mcmc_summary,
    }


def _plot_ellipse(ax, mean, cov2, *, color, ls="-", lw=2.0, label=None, fill_alpha=0.0):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for nsig, alpha_mult in ((1.515, 1.0), (2.486, 0.55)):  # 68% and 95% 2D CL
        w, h = 2.0 * nsig * np.sqrt(np.maximum(vals, 0.0))
        ell = Ellipse(
            xy=mean,
            width=w,
            height=h,
            angle=angle,
            edgecolor=color,
            facecolor=color if fill_alpha > 0 else "none",
            alpha=fill_alpha * alpha_mult if fill_alpha > 0 else 1.0,
            lw=lw if nsig < 2.0 else lw * 0.7,
            ls=ls,
            label=label if nsig < 2.0 else None,
        )
        ax.add_patch(ell)
        if fill_alpha > 0:
            ell_edge = Ellipse(
                xy=mean,
                width=w,
                height=h,
                angle=angle,
                edgecolor=color,
                facecolor="none",
                lw=lw if nsig < 2.0 else lw * 0.7,
                ls=ls,
            )
            ax.add_patch(ell_edge)


def main():
    plt.style.use("docs/assets/narcissus.mplstyle")

    cosmo_fid = Cosmology(
        omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06
    )

    print("=== Joint 3D x 2D Lensing Degeneracy-Breaking Benchmarks ===")
    regimes = [
        run_joint_regime_benchmark(
            "specz_desi_lrg",
            z_eff=0.51,
            sigma_z0=0.0,
            f_out=0.0,
            b1_fid=2.0,
            v_3d=3.5e9,
            area_deg2=4800.0,
            l_par_mpc=650.0,
            nbar_3d=2.5e-4,
            n_src_arcmin2=10.0,
            z_src_mean=0.95,
            run_mcmc=True,
        ),
        run_joint_regime_benchmark(
            "photoz_highz_sigma0p01",
            z_eff=0.70,
            sigma_z0=0.01,
            f_out=0.02,
            b1_fid=1.8,
            v_3d=6.0e9,
            area_deg2=4800.0,
            l_par_mpc=750.0,
            nbar_3d=5.0e-4,
            n_src_arcmin2=12.0,
            z_src_mean=1.15,
            run_mcmc=True,
        ),
        run_joint_regime_benchmark(
            "lsx_lowz_sigma0p008",
            z_eff=0.30,
            sigma_z0=0.008,
            f_out=0.02,
            b1_fid=1.4,
            v_3d=1.5e9,
            area_deg2=4800.0,
            l_par_mpc=500.0,
            nbar_3d=2.0e-3,
            n_src_arcmin2=10.0,
            z_src_mean=0.80,
            run_mcmc=True,
        ),
    ]
    for r in regimes:
        print(
            f"  [{r['name']}] sigma_z0={r['sigma_z0']} | "
            f"sigma(S8): 3D={r['sigma_S8']['3d_only']:.4f}, 2D={r['sigma_S8']['2d_only']:.4f}, "
            f"Joint={r['sigma_S8']['joint']:.4f} | "
            f"sigma(sigma8): 3D={r['sigma_3d'][1]:.4f} -> Joint={r['sigma_joint'][1]:.4f} | "
            f"sigma(b1): 3D={r['sigma_3d'][2]:.4f} -> Joint={r['sigma_joint'][2]:.4f} | "
            f"max|rho_3D2D|={r['max_abs_3d2d_corr']:.4f}"
        )

    # Save JSON summary
    summary = {
        "joint_regimes": regimes,
    }
    Path("validation/results/fullshape_joint.json").write_text(json.dumps(summary, indent=1) + "\n")

    # --- Figure: Joint degeneracy-breaking contours (Spec-z vs sigma_NMAD=0.01) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, reg, title in zip(
        axes,
        [regimes[0], regimes[1]],
        [
            r"Spec-$z$ DESI-like ($z=0.51$, $\sigma_{\rm NMAD}=0$)",
            r"High-$z$ Photo-$z$ ($z=0.70$, $\sigma_{\rm NMAD}=0.01$, $f_{\rm out}=0.02$)",
        ],
    ):
        # Plot (b1, sigma_8) plane: indices (2, 1)
        idx = [2, 1]
        mean_2d = np.array([reg["theta_fid"][2], reg["theta_fid"][1]])
        c3 = np.asarray(reg["cov_3d_param"])[np.ix_(idx, idx)]
        c2 = np.asarray(reg["cov_2d_param"])[np.ix_(idx, idx)]
        cj = np.asarray(reg["cov_joint_param"])[np.ix_(idx, idx)]

        _plot_ellipse(ax, mean_2d, c3, color="#1f77b4", lw=2.0, label=r"3D $P_0 + P_2$ only")
        _plot_ellipse(ax, mean_2d, c2, color="#ff7f0e", ls="--", lw=2.0, label=r"2D $\Delta\Sigma(R)$ only")
        _plot_ellipse(ax, mean_2d, cj, color="#2ca02c", lw=2.2, fill_alpha=0.25, label=r"Joint 3D + 2D (with $C_{\rm cross}$)")
        ax.plot(mean_2d[0], mean_2d[1], "k+", ms=8, mew=1.5)

        dx = max(3.2 * math.sqrt(c3[0, 0]), 3.2 * math.sqrt(cj[0, 0]), 0.12)
        dy = max(3.2 * math.sqrt(c3[1, 1]), 3.2 * math.sqrt(cj[1, 1]), 0.06)
        ax.set_xlim(mean_2d[0] - min(dx, 0.45), mean_2d[0] + min(dx, 0.45))
        ax.set_ylim(mean_2d[1] - min(dy, 0.22), mean_2d[1] + min(dy, 0.22))
        ax.set_xlabel(r"Linear galaxy bias $b_1$")
        ax.set_ylabel(r"Clustering amplitude $\sigma_8$")
        ax.set_title(title, fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig("docs/figures/fullshape_joint_contours.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
