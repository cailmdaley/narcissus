"""Validate hybrid Lagrangian bias against a real particle-found N-body halo HOD oracle.

Evolves an ensemble of `512^3` particle lightcones (`fields.nbody.pm_shells` or
`fields.nbody.emulator_shells` with `operators=nbody.SCALAR_OPERATORS`), finds dark-matter
haloes directly in the evolved particles (`fields.halos.pm_lightcone_halos` /
`emulator_lightcone_halos`), populates those haloes with a Zheng et al. (2007) HOD
(`galaxies.clustering.populate_halos_hod`), and runs `galaxies.clustering.bias_closure`.

Writes `validation/results/bias_closure_halos.json`, `.npz`, and updates `docs/figures/bias_closure.png`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
STYLE = ROOT / "docs" / "assets" / "narcissus.mplstyle"

HOD_PM = dict(log10_m_min=12.3, sigma_log10_m=0.3, log10_m0=12.3, log10_m1=13.5, alpha_sat=1.0)
HOD_EMU = dict(log10_m_min=13.3, sigma_log10_m=0.3, log10_m0=13.3, log10_m1=14.3, alpha_sat=1.0)


def _counts_map(ra: np.ndarray, dec: np.ndarray, nside: int) -> np.ndarray:
    import ducc0
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = np.column_stack([np.radians(90.0 - dec), np.radians(ra)])
    pix = hpx.ang2pix(ang)
    return np.bincount(pix, minlength=12 * nside * nside).astype(np.float64)


def _cumulative_chi2(diff: np.ndarray, se: np.ndarray, ell_eff: np.ndarray) -> list[dict[str, float]]:
    from scipy.stats import chi2 as chi2_dist
    rows = []
    for i in range(len(ell_eff)):
        sl = slice(0, i + 1)
        dof = i + 1
        c2 = float(np.sum((diff[sl] / se[sl]) ** 2))
        rows.append(dict(ell_max_eff=float(ell_eff[i]), dof=dof, chi2=c2, pte=float(chi2_dist.sf(c2, dof))))
    return rows


def plot_comparison(real_npz: Path, real_json: Path, fig_path: Path, poisson_json: Path | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(str(STYLE))
    d = np.load(real_npz)
    meta = json.loads(real_json.read_text())
    ell = d["ell_eff"]
    chi_eff = float(meta["chi_eff_mpc"])
    h = float(meta["config"]["h"])
    lmax_fit = float(meta["config"]["lmax_fit"])
    to_k = lambda l: (l + 0.5) / (chi_eff * h)  # noqa: E731
    to_l = lambda k: k * chi_eff * h - 0.5  # noqa: E731

    poisson = json.loads(poisson_json.read_text()) if (poisson_json and poisson_json.exists()) else None

    fig, axes = plt.subplots(3, 1, figsize=(6.6, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.15, 0.9]})

    ax = axes[0]
    ax.axhspan(0.95, 1.05, color="0.9", zorder=0)
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":")
    ax.errorbar(ell, d["hyb_ratio_gg_with_shot"], yerr=d["hyb_se_ratio_gg_with_shot"], fmt="o-", color="C0", ms=4,
                label=r"Hybrid bias (4-param) + $c_{\rm shot}$, N-body halo HOD")
    ax.errorbar(ell, d["lin_ratio_gg_with_shot"], yerr=d["lin_se_ratio_gg_with_shot"], fmt="s--", color="C1", ms=3.5, alpha=0.85,
                label=r"Linear bias ($b_1$) + $c_{\rm shot}$, N-body halo HOD")
    if poisson is not None:
        ax.plot(poisson["hybrid"]["ell_eff"], poisson["hybrid"]["ratio_gg_with_shot"], ":", color="0.4", lw=1.2,
                label="Hybrid bias (Poisson-shell oracle)")
    ax.set_ylabel(r"$C_\ell^{gg,\mathrm{model}} / C_\ell^{gg,\mathrm{HOD}}$")
    ax.set_ylim(0.75, 1.25)
    ax.legend(fontsize=7.5, loc="lower left")
    top = ax.secondary_xaxis("top", functions=(to_k, to_l))
    top.set_xlabel(r"$k = (\ell + 1/2) / \chi_{\rm eff}\;[h\,\mathrm{Mpc}^{-1}]$")

    ax = axes[1]
    ax.axhspan(0.95, 1.05, color="0.9", zorder=0)
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":")
    ax.errorbar(ell, d["hyb_ratio_gm"], yerr=d["hyb_se_ratio_gm"], fmt="o-", color="C0", ms=4,
                label="Hybrid bias (4-param), N-body halo HOD")
    ax.errorbar(ell, d["lin_ratio_gm"], yerr=d["lin_se_ratio_gm"], fmt="s--", color="C1", ms=3.5, alpha=0.85,
                label=r"Linear bias ($b_1$), N-body halo HOD")
    if poisson is not None:
        ax.plot(poisson["hybrid"]["ell_eff"], poisson["hybrid"]["ratio_gm"], ":", color="0.4", lw=1.2,
                label="Hybrid bias (Poisson-shell oracle)")
    ax.set_ylabel(r"$C_\ell^{gm,\mathrm{model}} / C_\ell^{gm,\mathrm{HOD}}$")
    ax.set_ylim(0.85, 1.15)
    ax.legend(fontsize=7.5, loc="lower left")

    ax = axes[2]
    ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax.axvline(lmax_fit, color="0.5", lw=0.8, ls=":", label=rf"$\ell_{{\max,\mathrm{{fit}}}} = {int(lmax_fit)}$")
    c_shot_h = meta["hybrid"]["c_shot"]
    cl_gg_o = d["hyb_cl_gg_oracle"]
    cl_gg_m = d["hyb_cl_gg_model_with_shot"] - c_shot_h
    cl_cross = 0.5 * (cl_gg_o + cl_gg_m - d["hyb_cl_err"])
    r_cc_tot = cl_cross / np.sqrt(np.maximum((cl_gg_o - c_shot_h) * cl_gg_m, 1e-30))
    ax.plot(ell, r_cc_tot, "o-", color="C0", ms=4, label=r"$r_{cc}$ (hybrid, $1/\bar n + c_{\rm shot}$ sub.)")
    ax.plot(ell, d["hyb_r_cc"], "o--", color="C0", ms=3, alpha=0.45, label=r"$r_{cc}$ (hybrid, naive $1/\bar n$ sub.)")
    if poisson is not None:
        ax.plot(poisson["hybrid"]["ell_eff"], poisson["hybrid"]["r_cc"], ":", color="0.4", lw=1.2,
                label=r"$r_{cc}$ (Poisson-shell oracle, naive $1/\bar n$)")
    ax.set_ylabel(r"Cross-correlation $r_{cc}$")
    ax.set_xlabel(r"Multipole $\ell$")
    ymax = max(1.05, float(np.max(d["hyb_r_cc"])) + 0.03)
    ax.set_ylim(0.80, ymax)
    ax.legend(fontsize=7.2, loc="lower left")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {fig_path}", flush=True)


def run_suite(args) -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.cosmology import theory
    from narcissus.fields import halos, nbody
    from narcissus.galaxies import clustering

    COSMO = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, sigma_8=0.811, A_s=None, n_s=0.965, m_nu=0.0)
    t0 = time.time()
    z_edges = np.array([0.3, 0.5])
    chi_bounds = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_edges)), dtype=np.float64)
    chi_edges = np.linspace(chi_bounds[0], chi_bounds[1], args.n_shells + 1)
    nbody_shells = nbody.shell_windows(COSMO, chi_edges)
    z_eff_shell = np.array([float(sh.zeff) for sh in nbody_shells])
    chi_eff_shell = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_eff_shell)), dtype=np.float64)

    hod = HOD_EMU if args.model == "emulator" else HOD_PM
    box_size = (1000.0 / float(COSMO.h)) if args.model == "emulator" else args.box_size

    k_grid = jnp.geomspace(1e-4, 20.0, 2048)
    pk_z0 = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))

    @jax.jit
    def make_delta(z_lat):
        return nbody.linear_field(z_lat, box_size, k_grid, pk_z0)

    @jax.jit
    def make_basis(delta_lin):
        if args.model == "emulator":
            return nbody.emulator_shells(
                COSMO, delta_lin, box_size=box_size, chi_edges=chi_edges, nside=args.nside,
                shells_per_node=1, tile=args.tile, n_blocks=8, margin=64.0,
                chunk_particles=2**22, operators=nbody.SCALAR_OPERATORS,
            )
        return nbody.pm_shells(
            COSMO, delta_lin, box_size=box_size, chi_edges=chi_edges, nside=args.nside,
            a_init=0.1, n_steps_init=args.n_steps_init, shells_per_step=1,
            mesh_factor=args.mesh_factor, n_blocks=8, margin=64.0,
            chunk_particles=2**22, neutrinos=False, operators=nbody.SCALAR_OPERATORS,
        )

    npix = 12 * args.nside * args.nside
    ops = nbody.SCALAR_OPERATORS
    basis_all = []
    delta_g = np.empty((args.n_real, npix), dtype=np.float64)
    shot = np.empty(args.n_real, dtype=np.float64)
    n_gal = np.empty(args.n_real, dtype=np.int64)
    n_halo = np.empty(args.n_real, dtype=np.int64)
    n_sat_arr = np.empty(args.n_real, dtype=np.int64)
    shell_counts_sum = np.zeros(args.n_shells, dtype=np.float64)

    for r in range(args.n_real):
        tr0 = time.time()
        k_ic, k_hod = jax.random.split(jax.random.key(args.seed + r), 2)
        z_lat = jax.random.normal(k_ic, (args.n_part,) * 3, dtype=jnp.float32)
        delta_lin = make_delta(z_lat)
        basis_r = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), jax.block_until_ready(make_basis(delta_lin)))

        if args.model == "emulator":
            lc = halos.emulator_lightcone_halos(
                COSMO, delta_lin, box_size=box_size, chi_edges=chi_edges,
                shells_per_node=1, tile=args.tile, min_particles=args.min_particles, backend="auto",
            )
        else:
            lc = halos.pm_lightcone_halos(
                COSMO, delta_lin, box_size=box_size, chi_edges=chi_edges,
                a_init=0.1, n_steps_init=args.n_steps_init, shells_per_step=1,
                mesh_factor=args.mesh_factor, min_particles=args.min_particles,
                backend="auto", neutrinos=False,
            )

        cat = clustering.populate_halos_hod(
            lc.ra, lc.dec, lc.z, lc.m200m, COSMO, k_hod,
            shell=lc.shell, n_shells=args.n_shells, v_rad=lc.v_rad, **hod,
        )
        cnt = _counts_map(cat.ra, cat.dec, args.nside)
        n_halo[r] = lc.size
        n_gal[r] = int(cnt.sum())
        n_sat_arr[r] = int(np.sum(~cat.central))
        shell_counts_sum += cat.shell_counts
        delta_g[r] = cnt / cnt.mean() - 1.0
        shot[r] = 4.0 * math.pi / cnt.sum()
        basis_all.append(basis_r)
        print(f"Real {r + 1}/{args.n_real}: n_halo={lc.size:,}, n_gal={n_gal[r]:,} "
              f"(f_sat={n_sat_arr[r]/n_gal[r]:.3f}), shot={shot[r]:.3e}, {time.time() - tr0:.1f}s", flush=True)

    p_shell = shell_counts_sum / shell_counts_sum.sum()
    z_eff = float(p_shell @ z_eff_shell)
    chi_eff = float(p_shell @ chi_eff_shell)
    f_sat = float(n_sat_arr.sum() / n_gal.sum())
    proj_basis = {op: np.stack([p_shell @ b[op] for b in basis_all], axis=0) for op in ops}

    ell_edges = np.unique(np.round(np.geomspace(12, args.lmax + 1, 16)).astype(int))
    with jax.default_device(jax.devices("cpu")[0]):
        hyb = clustering.bias_closure(
            proj_basis, delta_g, ell_edges, lmax=args.lmax, lmin_fit=10, lmax_fit=args.lmax_fit,
            shot_noise=shot, operators=("delta", "delta2", "s2", "nabla2delta"), nthreads=args.n_threads,
        )
        lin = clustering.bias_closure(
            proj_basis, delta_g, ell_edges, lmax=args.lmax, lmin_fit=10, lmax_fit=args.lmax_fit,
            shot_noise=shot, operators=("delta",), nthreads=args.n_threads,
        )

        split = None
        if args.n_real >= 4:
            mid = args.n_real // 2
            b_tr = {op: v[:mid] for op, v in proj_basis.items()}
            coef_tr = clustering.fit_hybrid_bias(b_tr, delta_g[:mid], lmax=args.lmax_fit, lmin=10, nthreads=args.n_threads)
            split = {"train_coefficients": coef_tr, "n_train": mid, "n_test": args.n_real - mid}

    hyb_chi2_gg = _cumulative_chi2(hyb["diff_gg_with_shot"], hyb["se_diff_gg_with_shot"], hyb["ell_eff"])
    hyb_chi2_gm = _cumulative_chi2(hyb["diff_gm"], hyb["se_diff_gm"], hyb["ell_eff"])
    lin_chi2_gg = _cumulative_chi2(lin["diff_gg_with_shot"], lin["se_diff_gg_with_shot"], lin["ell_eff"])
    lin_chi2_gm = _cumulative_chi2(lin["diff_gm"], lin["se_diff_gm"], lin["ell_eff"])

    def _max_close(rows):
        ok = [r["ell_max_eff"] for r in rows if r["pte"] > 0.05]
        return float(max(ok)) if ok else 0.0

    summary = {
        "config": dict(
            model=args.model, oracle="nbody-halos", n_real=args.n_real, n_part=args.n_part,
            box_size_mpc=box_size, mesh_factor=args.mesh_factor, n_steps_init=args.n_steps_init,
            min_particles=args.min_particles, nside=args.nside, lmax=args.lmax, n_shells=args.n_shells,
            lmin_fit=10, lmax_fit=args.lmax_fit, z_range=[0.3, 0.5],
            h=float(COSMO.h), omega_m=float(COSMO.omega_m), sigma_8=float(COSMO.sigma_8),
            hod=hod, seed=args.seed, wall_seconds=time.time() - t0,
        ),
        "z_eff": z_eff,
        "chi_eff_mpc": chi_eff,
        "p_shell": p_shell.tolist(),
        "satellite_fraction": f_sat,
        "mean_n_halo": float(n_halo.mean()),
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
    if args.out_fig is not None:
        plot_comparison(args.out_npz, args.out_json, args.out_fig, RESULTS / "bias_closure.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["pm", "emulator"], default="pm")
    p.add_argument("--n-real", type=int, default=8)
    p.add_argument("--n-part", type=int, default=512)
    p.add_argument("--box-size", type=float, default=600.0)
    p.add_argument("--mesh-factor", type=int, default=2)
    p.add_argument("--n-steps-init", type=int, default=8)
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--min-particles", type=int, default=20)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--lmax", type=int, default=512)
    p.add_argument("--n-shells", type=int, default=6)
    p.add_argument("--lmax-fit", type=int, default=250)
    p.add_argument("--n-threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--out-json", type=Path, default=RESULTS / "bias_closure_halos.json")
    p.add_argument("--out-npz", type=Path, default=RESULTS / "bias_closure_halos.npz")
    p.add_argument("--out-fig", type=Path, default=FIGURES / "bias_closure.png")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        plot_comparison(args.out_npz, args.out_json, args.out_fig, RESULTS / "bias_closure.json")
        return
    run_suite(args)


if __name__ == "__main__":
    main()
