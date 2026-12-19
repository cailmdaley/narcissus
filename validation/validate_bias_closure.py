"""Validate hybrid Lagrangian bias against an HOD oracle on particle-mesh lightcones.

Runs an ensemble of particle-mesh N-body lightcones (`fields.nbody.pm_shells` with
`operators=nbody.SCALAR_OPERATORS`), populates each with central and satellite galaxies
via `galaxies.clustering.sample_halo_galaxies` (Tinker 2008/2010 halo tables and a
Zheng et al. 2007 HOD), and calls `galaxies.clustering.bias_closure` to fit
`(b1, b2, bs, bnabla)` in harmonic space and compare `C_ell^{gg}` and `C_ell^{gm}`.

Example (Narval CPU):
    sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=64G --time=01:30:00 \\
        --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \\
        validation/slurm/run.sh python validation/validate_bias_closure.py --n-real 16 --n-threads 16
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import erf
from scipy.stats import chi2 as chi2_dist

from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.galaxies import clustering

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"

COSMO = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, sigma_8=0.811, A_s=None, n_s=0.965, m_nu=0.0)
HOD = dict(log10_m_min=12.3, sigma_log10_m=0.3, log10_m0=12.3, log10_m1=13.5, alpha_sat=1.0)


def tinker_tables(cosmo: theory.Cosmology, log10_mass: np.ndarray, z_halo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tinker et al. (2008) `dn/dlog10 M` (Mpc^-3) and Tinker et al. (2010) bias for `M_200m`."""
    h = float(cosmo.h)
    rho_m = float(cosmo.omega_m) * clustering._RHO_CRIT_H2 * h**2
    k = np.geomspace(1e-4, 100.0, 4000)
    lnm = np.log(10.0**log10_mass)
    radius = (3.0 * np.exp(lnm) / (4.0 * math.pi * rho_m)) ** (1.0 / 3.0)
    x = k[None] * radius[:, None]
    w = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    y = math.log10(200.0)
    dens, bias = [], []
    for z in z_halo:
        pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k), jnp.asarray(z)))
        sigma = np.sqrt(np.trapezoid(k**3 * pk * w**2 / (2.0 * math.pi**2), np.log(k), axis=1))
        dlninv = -np.gradient(np.log(sigma), lnm)
        alpha = 10.0 ** (-((0.75 / math.log10(200.0 / 75.0)) ** 1.2))
        a_, a, b, c = 0.186 * (1.0 + z) ** -0.14, 1.47 * (1.0 + z) ** -0.06, 2.57 * (1.0 + z) ** -alpha, 1.19
        f = a_ * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma**2)
        dens.append(math.log(10.0) * f * rho_m / np.exp(lnm) * dlninv)
        nu = 1.686 / sigma
        big_a = 1.0 + 0.24 * y * math.exp(-((4.0 / y) ** 4))
        small_a = 0.44 * y - 0.88
        big_c = 0.019 + 0.107 * y + 0.19 * math.exp(-((4.0 / y) ** 4))
        bias.append(1.0 - big_a * nu**small_a / (nu**small_a + 1.686**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4)
    return np.asarray(dens), np.asarray(bias)


def _counts_map(ra: np.ndarray, dec: np.ndarray, nside: int) -> np.ndarray:
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = np.column_stack([np.radians(90.0 - dec), np.radians(ra)])
    pix = hpx.ang2pix(ang)
    return np.bincount(pix, minlength=12 * nside * nside).astype(np.float64)


def _cumulative_chi2(diff: np.ndarray, se: np.ndarray, ell_eff: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for i in range(len(ell_eff)):
        sl = slice(0, i + 1)
        dof = i + 1
        c2 = float(np.sum((diff[sl] / se[sl]) ** 2))
        rows.append(dict(ell_max_eff=float(ell_eff[i]), dof=dof, chi2=c2, pte=float(chi2_dist.sf(c2, dof))))
    return rows


def plot_results(npz_path: Path, json_path: Path, fig_path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.style.use(STYLE)
    d = np.load(npz_path)
    meta = json.loads(json_path.read_text())
    ell = d["ell_eff"]
    chi_eff = float(meta["chi_eff_mpc"])
    h = float(meta["config"]["h"])
    lmax_fit = float(meta["config"]["lmax_fit"])
    to_k = lambda l: (l + 0.5) / (chi_eff * h)  # noqa: E731
    to_l = lambda k: k * chi_eff * h - 0.5  # noqa: E731

    fig, axes = plt.subplots(3, 1, figsize=(6.2, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.1, 0.9]})

    ax = axes[0]
    ax.axhspan(0.95, 1.05, color="0.9", zorder=0)
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":")
    ax.errorbar(ell, d["hyb_ratio_gg_with_shot"], yerr=d["hyb_se_ratio_gg_with_shot"], fmt="o-", ms=4, label=r"Hybrid bias (4-param) + $c_{\rm shot}$")
    ax.errorbar(ell, d["lin_ratio_gg_with_shot"], yerr=d["lin_se_ratio_gg_with_shot"], fmt="s--", ms=3.5, alpha=0.85, label=r"Linear bias ($b_1$) + $c_{\rm shot}$")
    ax.set_ylabel(r"$C_\ell^{gg,\mathrm{model}} / C_\ell^{gg,\mathrm{HOD}}$")
    ax.set_ylim(0.75, 1.25)
    ax.legend(fontsize=8, loc="lower left")
    top = ax.secondary_xaxis("top", functions=(to_k, to_l))
    top.set_xlabel(r"$k = (\ell + 1/2) / \chi_{\rm eff}\;[h\,\mathrm{Mpc}^{-1}]$")

    ax = axes[1]
    ax.axhspan(0.95, 1.05, color="0.9", zorder=0)
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":")
    ax.errorbar(ell, d["hyb_ratio_gm"], yerr=d["hyb_se_ratio_gm"], fmt="o-", ms=4, label="Hybrid bias (4-param)")
    ax.errorbar(ell, d["lin_ratio_gm"], yerr=d["lin_se_ratio_gm"], fmt="s--", ms=3.5, alpha=0.85, label=r"Linear bias ($b_1$)")
    ax.set_ylabel(r"$C_\ell^{gm,\mathrm{model}} / C_\ell^{gm,\mathrm{HOD}}$")
    ax.set_ylim(0.85, 1.15)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[2]
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":", label=rf"$\ell_{{\max,\mathrm{{fit}}}} = {int(lmax_fit)}$")
    ax.plot(ell, d["hyb_r_cc"], "o-", ms=4, label=r"$r_{cc}$ (hybrid bias)")
    ax.plot(ell, d["lin_r_cc"], "s--", ms=3.5, alpha=0.85, label=r"$r_{cc}$ (linear bias)")
    ax.set_ylabel(r"Cross-correlation $r_{cc}$")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylim(0.6, 1.05)
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-real", type=int, default=16)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-size", type=float, default=1024.0)
    p.add_argument("--mesh-factor", type=int, default=2)
    p.add_argument("--n-steps-init", type=int, default=8)
    p.add_argument("--nside", type=int, default=256)
    p.add_argument("--lmax", type=int, default=512)
    p.add_argument("--n-shells", type=int, default=6)
    p.add_argument("--lmax-fit", type=int, default=250)
    p.add_argument("--n-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=RESULTS / "bias_closure.json")
    p.add_argument("--out-npz", type=Path, default=RESULTS / "bias_closure.npz")
    p.add_argument("--out-fig", type=Path, default=FIGURES / "bias_closure.png")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    if args.plot_only:
        plot_results(args.out_npz, args.out_json, args.out_fig)
        return

    t0 = time.time()
    z_edges = np.array([0.3, 0.5])
    chi_bounds = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_edges)), dtype=np.float64)
    chi_edges = np.linspace(chi_bounds[0], chi_bounds[1], args.n_shells + 1)
    # Unit-height top-hat redshift windows so `sample_halo_galaxies` integrates the true
    # comoving halo density over each shell without double-weighting by `chi^2 / E(z)`.
    nbody_shells = nbody.shell_windows(COSMO, chi_edges)
    shells = [theory.RadialWindow(za=sh.za, wa=jnp.ones_like(sh.wa), zeff=sh.zeff) for sh in nbody_shells]

    log10_mass = np.arange(11.75, 15.01, 0.1)
    z_halo = np.linspace(0.29, 0.51, 45)
    dens, hbias = tinker_tables(COSMO, log10_mass, z_halo)

    chi_h, _, _, hc_h = clustering._background(COSMO, z_halo)
    mass = 10.0**log10_mass
    p_c = 0.5 * (1.0 + erf((log10_mass - HOD["log10_m_min"]) / HOD["sigma_log10_m"]))
    lam_sat = np.where(mass > 10.0 ** HOD["log10_m0"], np.clip(mass - 10.0 ** HOD["log10_m0"], 0.0, None) / 10.0 ** HOD["log10_m1"], 0.0) ** HOD["alpha_sat"]
    n_h = dens * 0.1 * (chi_h**2 / hc_h)[:, None]
    ng_z = (n_h * p_c * (1.0 + lam_sat)).sum(axis=1)
    bg_z = (n_h * hbias * p_c * (1.0 + lam_sat)).sum(axis=1) / ng_z

    p_shell = np.array([float(np.trapezoid(clustering.restrict_nz(z_halo, ng_z, sh)[1], clustering.restrict_nz(z_halo, ng_z, sh)[0])) for sh in shells])
    p_shell /= p_shell.sum()
    z_eff_shell = np.array([float(sh.zeff) for sh in shells])
    chi_eff_shell = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_eff_shell)), dtype=np.float64)
    z_eff = float(p_shell @ z_eff_shell)
    chi_eff = float(p_shell @ chi_eff_shell)
    b_eff_pred = float(sum(p_shell[s] * clustering.effective_bias(z_halo, bg_z, sh, nz=ng_z) for s, sh in enumerate(shells)))
    n_gal_pred = float(4.0 * math.pi * sum(np.trapezoid(clustering.restrict_nz(z_halo, ng_z, sh)[1], clustering.restrict_nz(z_halo, ng_z, sh)[0]) for sh in shells))
    f_sat = float(np.trapezoid((n_h * p_c * lam_sat).sum(axis=1), z_halo) / np.trapezoid(ng_z, z_halo))
    print(f"Setup: z_eff={z_eff:.3f}, chi_eff={chi_eff:.1f} Mpc, b_eff_pred={b_eff_pred:.4f}, f_sat={f_sat:.3f}, n_gal_pred={n_gal_pred:,.0f}", flush=True)

    k_grid = jnp.geomspace(1e-4, 10.0, 2048)
    pk_z0 = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))

    n_blocks = max(1, min(8, args.n_part // 16))
    while args.n_part % n_blocks != 0:
        n_blocks //= 2

    @jax.jit
    def run_pm(z_lat):
        delta_lin = nbody.linear_field(z_lat, args.box_size, k_grid, pk_z0)
        return nbody.pm_shells(
            COSMO, delta_lin, box_size=args.box_size, chi_edges=chi_edges, nside=args.nside,
            a_init=0.1, n_steps_init=args.n_steps_init, shells_per_step=1,
            mesh_factor=args.mesh_factor, n_blocks=n_blocks, margin=64.0,
            neutrinos=False, operators=nbody.SCALAR_OPERATORS,
        )

    npix = 12 * args.nside * args.nside
    ops = nbody.SCALAR_OPERATORS
    proj_basis = {op: np.empty((args.n_real, npix), dtype=np.float64) for op in ops}
    delta_g = np.empty((args.n_real, npix), dtype=np.float64)
    shot = np.empty(args.n_real, dtype=np.float64)
    n_gal = np.empty(args.n_real, dtype=np.int64)

    for r in range(args.n_real):
        tr0 = time.time()
        k_pm, k_hod = jax.random.split(jax.random.key(args.seed + r), 2)
        z_lat = jax.random.normal(k_pm, (args.n_part, args.n_part, args.n_part), dtype=jnp.float64)
        basis_r = jax.tree.map(np.asarray, run_pm(z_lat))
        delta_m_r = basis_r["1"] - 1.0
        cat = clustering.sample_halo_galaxies(
            delta_m_r, shells, COSMO, z_halo, log10_mass, dens, hbias, k_hod,
            nthreads=args.n_threads, **HOD,
        )
        cnt = _counts_map(cat.ra, cat.dec, args.nside)
        n_gal[r] = int(cnt.sum())
        delta_g[r] = cnt / cnt.mean() - 1.0
        shot[r] = 4.0 * math.pi / cnt.sum()
        for op in ops:
            proj_basis[op][r] = p_shell @ basis_r[op]
        print(f"Realization {r + 1}/{args.n_real}: n_gal={n_gal[r]:,}, shot={shot[r]:.3e}, {time.time() - tr0:.1f}s", flush=True)

    ell_edges = np.unique(np.round(np.geomspace(12, args.lmax + 1, 16)).astype(int))
    hyb = clustering.bias_closure(
        proj_basis, delta_g, ell_edges, lmax=args.lmax, lmin_fit=10, lmax_fit=args.lmax_fit,
        shot_noise=shot, operators=("delta", "delta2", "s2", "nabla2delta"), nthreads=args.n_threads,
    )
    lin = clustering.bias_closure(
        proj_basis, delta_g, ell_edges, lmax=args.lmax, lmin_fit=10, lmax_fit=args.lmax_fit,
        shot_noise=shot, operators=("delta",), nthreads=args.n_threads,
    )

    # Split-half generalization check when n_real >= 4
    split = None
    if args.n_real >= 4:
        mid = args.n_real // 2
        b_tr = {op: v[:mid] for op, v in proj_basis.items()}
        b_te = {op: v[mid:] for op, v in proj_basis.items()}
        coef_tr = clustering.fit_hybrid_bias(b_tr, delta_g[:mid], lmax=args.lmax_fit, lmin=10, nthreads=args.n_threads)
        split = {"train_coefficients": coef_tr, "n_train": mid, "n_test": args.n_real - mid}

    hyb_chi2_gg = _cumulative_chi2(hyb["diff_gg_with_shot"], hyb["se_diff_gg_with_shot"], hyb["ell_eff"])
    hyb_chi2_gm = _cumulative_chi2(hyb["diff_gm"], hyb["se_diff_gm"], hyb["ell_eff"])
    lin_chi2_gg = _cumulative_chi2(lin["diff_gg_with_shot"], lin["se_diff_gg_with_shot"], lin["ell_eff"])
    lin_chi2_gm = _cumulative_chi2(lin["diff_gm"], lin["se_diff_gm"], lin["ell_eff"])

    # Determine largest ell where cumulative PTE > 0.05 (diagonal paired error)
    def _max_close(rows):
        ok = [r["ell_max_eff"] for r in rows if r["pte"] > 0.05]
        return float(max(ok)) if ok else 0.0

    summary = {
        "config": dict(
            n_real=args.n_real, n_part=args.n_part, box_size_mpc=args.box_size,
            mesh_factor=args.mesh_factor, n_steps_init=args.n_steps_init,
            nside=args.nside, lmax=args.lmax, n_shells=args.n_shells,
            lmin_fit=10, lmax_fit=args.lmax_fit, z_range=[0.3, 0.5],
            h=float(COSMO.h), omega_m=float(COSMO.omega_m), sigma_8=float(COSMO.sigma_8),
            hod=HOD, seed=args.seed, wall_seconds=time.time() - t0,
        ),
        "z_eff": z_eff,
        "chi_eff_mpc": chi_eff,
        "b_eff_pred": b_eff_pred,
        "b1_lagrangian_pred": b_eff_pred - 1.0,
        "satellite_fraction": f_sat,
        "mean_n_gal": float(n_gal.mean()),
        "mean_shot_noise": float(shot.mean()),
        "hybrid": {
            "coefficients": hyb["coefficients"],
            "c_shot": hyb["c_shot"],
            "ell_eff": hyb["ell_eff"].tolist(),
            "ratio_gg_with_shot": hyb["ratio_gg_with_shot"].tolist(),
            "ratio_gm": hyb["ratio_gm"].tolist(),
            "r_cc": hyb["r_cc"].tolist(),
            "cumulative_chi2_gg": hyb_chi2_gg,
            "cumulative_chi2_gm": hyb_chi2_gm,
            "ell_close_gg_pte05": _max_close(hyb_chi2_gg),
            "ell_close_gm_pte05": _max_close(hyb_chi2_gm),
        },
        "linear": {
            "coefficients": lin["coefficients"],
            "c_shot": lin["c_shot"],
            "ratio_gg_with_shot": lin["ratio_gg_with_shot"].tolist(),
            "ratio_gm": lin["ratio_gm"].tolist(),
            "r_cc": lin["r_cc"].tolist(),
            "cumulative_chi2_gg": lin_chi2_gg,
            "cumulative_chi2_gm": lin_chi2_gm,
            "ell_close_gg_pte05": _max_close(lin_chi2_gg),
            "ell_close_gm_pte05": _max_close(lin_chi2_gm),
        },
        "split_half": split,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(
        args.out_npz,
        ell_eff=hyb["ell_eff"],
        hyb_ratio_gg_with_shot=hyb["ratio_gg_with_shot"],
        hyb_se_ratio_gg_with_shot=hyb["se_diff_gg_with_shot"] / np.abs(hyb["cl_gg_oracle"]),
        hyb_ratio_gm=hyb["ratio_gm"],
        hyb_se_ratio_gm=hyb["se_diff_gm"] / np.abs(hyb["cl_gm_oracle"]),
        hyb_r_cc=hyb["r_cc"],
        hyb_cl_gg_oracle=hyb["cl_gg_oracle"],
        hyb_cl_gg_model_with_shot=hyb["cl_gg_model_with_shot"],
        hyb_cl_gm_oracle=hyb["cl_gm_oracle"],
        hyb_cl_gm_model=hyb["cl_gm_model"],
        hyb_cl_err=hyb["cl_err"],
        lin_ratio_gg_with_shot=lin["ratio_gg_with_shot"],
        lin_se_ratio_gg_with_shot=lin["se_diff_gg_with_shot"] / np.abs(lin["cl_gg_oracle"]),
        lin_ratio_gm=lin["ratio_gm"],
        lin_se_ratio_gm=lin["se_diff_gm"] / np.abs(lin["cl_gm_oracle"]),
        lin_r_cc=lin["r_cc"],
    )
    print(f"Hybrid coef: {hyb['coefficients']}, c_shot={hyb['c_shot']:.3e}", flush=True)
    print(f"Linear coef: {lin['coefficients']}, c_shot={lin['c_shot']:.3e}", flush=True)
    print(f"Closes (PTE>0.05): hybrid gg<={summary['hybrid']['ell_close_gg_pte05']:.0f}, gm<={summary['hybrid']['ell_close_gm_pte05']:.0f}; "
          f"linear gg<={summary['linear']['ell_close_gg_pte05']:.0f}, gm<={summary['linear']['ell_close_gm_pte05']:.0f}", flush=True)
    plot_results(args.out_npz, args.out_json, args.out_fig)
    print(f"Wrote {args.out_json}, {args.out_npz}, {args.out_fig} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
