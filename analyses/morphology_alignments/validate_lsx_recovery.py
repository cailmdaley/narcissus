"""LSx-style w_g+(r_p) catalogue recovery and random-orientation null test.

Generates 3D simulated galaxy catalogues from Narcissus's `nbody` linear density
and tidal fields across three LSx-like redshift slices (z = 0.13, 0.28, 0.45),
assigns shapes with both the 3D spin/spheroid oracle (`sample_morphology_shapes`)
and the fast evaluator (`morphology_intrinsic_shear`), and measures projected
w_g+(r_p) and w_gx(r_p) over r_p in [6, 65] Mpc with Pi_max = 60 Mpc.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import jv

from narcissus.cosmology import theory
from narcissus.fields import alignments, nbody
from narcissus.galaxies import morphology_alignments as ma

jax.config.update("jax_enable_x64", True)

OUT_DIR = Path("/mnt/calum/work/morphology_ia_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def measure_projected_wgp_box(
    delta_3d: np.ndarray,
    e1_3d: np.ndarray,
    e2_3d: np.ndarray,
    box_size: float,
    rp_edges: np.ndarray,
    pi_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure projected w_g+(r_p) and w_gx(r_p) on a periodic 3D grid with |Pi| <= pi_max.

    Uses exact 3D FFT cross-correlation of the overdensity `delta_3d` with the
    shape fields `(e1_3d, e2_3d)` (where x=East, y=North, z=LOS), integrates over
    `|z| <= pi_max`, and averages radially in `rp_edges` with radial spin-2 rotation
    `e_+ = +(e1 cos 2phi + e2 sin 2phi)`, `e_x = -(e1 sin 2phi - e2 cos 2phi)`.
    """
    n = delta_3d.shape[0]
    dx = box_size / n
    dk = np.fft.rfftn(delta_3d)
    e1k = np.fft.rfftn(e1_3d)
    e2k = np.fft.rfftn(e2_3d)
    # Cross-correlation xi(r) = <delta(x) e(x + r)> = IFFT(conj(delta_k) * e_k) / N^3
    xi1 = np.fft.irfftn(np.conj(dk) * e1k, s=(n, n, n)) / (n**3)
    xi2 = np.fft.irfftn(np.conj(dk) * e2k, s=(n, n, n)) / (n**3)

    # Periodic coordinates in [-L/2, L/2)
    coords = np.fft.fftfreq(n, d=1.0 / box_size)
    pi_mask = np.abs(coords) <= pi_max
    # Integrate along z (axis 2)
    w1_2d = np.sum(xi1[:, :, pi_mask], axis=2) * dx
    w2_2d = np.sum(xi2[:, :, pi_mask], axis=2) * dx

    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    rp = np.hypot(xx, yy)
    safe = np.where(rp > 0, rp**2, 1.0)
    cos2phi = np.where(rp > 0, (xx**2 - yy**2) / safe, 0.0)
    sin2phi = np.where(rp > 0, 2.0 * xx * yy / safe, 0.0)

    wp_2d = w1_2d * cos2phi + w2_2d * sin2phi
    wx_2d = -w1_2d * sin2phi + w2_2d * cos2phi

    nb = len(rp_edges) - 1
    rp_mean = np.zeros(nb)
    wgp = np.zeros(nb)
    wgx = np.zeros(nb)
    for i in range(nb):
        m = (rp >= rp_edges[i]) & (rp < rp_edges[i + 1])
        rp_mean[i] = float(np.mean(rp[m]))
        wgp[i] = float(np.mean(wp_2d[m]))
        wgx[i] = float(np.mean(wx_2d[m]))
    return rp_mean, wgp, wgx


def measure_box_theory_template(
    delta_3d: np.ndarray,
    s_3d: np.ndarray,
    box_size: float,
    rp_edges: np.ndarray,
    pi_max: float,
) -> np.ndarray:
    """Exact box-realisation tidal template w_{delta, t+}(r_p) for unit C_1 = -1.

    Comparing w_g+(r_p) against -C_1(z) * template removes cosmic variance of the
    realisation, while also allowing direct comparison to analytic Hankel theory.
    """
    t1 = s_3d[..., 0] - s_3d[..., 1]  # s_xx - s_yy
    t2 = 2.0 * s_3d[..., 2]           # 2 s_xy
    _, w_t, _ = measure_projected_wgp_box(delta_3d, -t1, -t2, box_size, rp_edges, pi_max)
    return w_t


def analytic_wgp_theory(
    cosmo: theory.Cosmology,
    z: float,
    a1: float,
    rp: np.ndarray,
    k_grid: np.ndarray,
    pk0: np.ndarray,
    pi_max: float,
) -> np.ndarray:
    """Exact linear-theory w_g+(r_p) with finite Pi_max projection.

    w_g+(r_p) = -C_1(z) D(z)^2 * int_0^inf (k_p dk_p)/(2 pi) J_2(k_p r_p)
                * [ (1/pi) int_{-inf}^{inf} dk_z sinc(k_z Pi_max / pi) * (2 Pi_max) * (k_p^2/k^2) P_0(k) ]
    """
    d_z = float(theory.linear_growth(cosmo, jnp.asarray([z]))[0])
    c1 = float(alignments.nla_amplitude(cosmo, jnp.asarray([z]), a_ia=a1)[0])
    # Integrate over k_perp and k_z on log-spaced grids
    kp = np.geomspace(1e-3, 1.5, 220)
    kz = np.geomspace(1e-4, 1.5, 160)
    kk = np.hypot(kp[:, None], kz[None, :])
    pk_2d = np.exp(np.interp(np.log(kk), np.log(k_grid), np.log(pk0)))
    # 2 * int_0^inf (dk_z / (2 pi)) * 2 * sin(k_z Pi_max) / k_z * (k_p^2 / k^2) P(k)
    win_kz = (2.0 / np.pi) * (np.sin(kz * pi_max) / kz)
    integrand_kz = win_kz[None, :] * (kp[:, None] ** 2 / kk**2) * pk_2d
    p_proj = np.trapezoid(integrand_kz, kz, axis=1)  # Mpc^2
    # Hankel J_2 integral: int (k_p dk_p)/(2 pi) J_2(k_p r_p) P_proj(k_p)
    j2 = jv(2, kp[:, None] * rp[None, :])
    w_unit = np.trapezoid((kp[:, None] / (2.0 * np.pi)) * j2 * p_proj[:, None], kp, axis=0)
    # Note: for positive mass, s_xx - s_yy < 0 radially, so <delta * (-t_+)> > 0;
    # with C_1 < 0 for A_1 > 0, w_g+ = (-C_1) * D(z)^2 * w_unit > 0!
    return (-c1) * (d_z**2) * w_unit


def run():
    cosmo = theory.Cosmology()
    params = ma.default_lsx_params()
    box_size = 420.0  # Mpc
    n_grid = 64
    pi_max = 60.0
    rp_edges = np.geomspace(6.5, 70.0, 9)

    k_grid = np.geomspace(1e-4, 10.0, 512)
    pk0 = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k_grid), 0.0))

    # Three LSx-like redshift slices
    z_slices = [0.13, 0.28, 0.45]
    n_real = 4  # 4 independent realisations per slice for error bars

    # Subsamples: (name, is_red, is_disc, log10_mstar, r_e_kpc)
    subsamples = [
        ("red_sph_lowM", 1.0, 0.0, 10.90, 4.0),
        ("red_sph_midM", 1.0, 0.0, 11.40, 5.5),
        ("red_sph_highM", 1.0, 0.0, 11.70, 7.5),
        ("blue_disc_small", 0.0, 1.0, 10.10, 2.8),
        ("blue_disc_large", 0.0, 1.0, 10.50, 9.0),
        ("null_random", 0.0, 1.0, 10.30, 4.6),  # A1 = 0 exactly
    ]

    # Flat-sky box projection: (ra=90, dec=0) -> east=(-1,0,0), north=(0,0,1)?
    # Simpler: at (ra=0, dec=0): radial=(1,0,0), east=(0,1,0), north=(0,0,1).
    # For x=East, y=North, z=LOS, map (x, y, z) -> (east, north, radial) by passing
    # ra=0, dec=0 and permuting tensor axes (z, x, y) -> (radial, east, north)!
    n_cells = n_grid**3
    ra0 = jnp.zeros(n_cells, dtype=jnp.float64)
    dec0 = jnp.zeros(n_cells, dtype=jnp.float64)

    results = {"box_size_mpc": box_size, "n_grid": n_grid, "pi_max_mpc": pi_max,
               "rp_edges": rp_edges.tolist(), "z_slices": z_slices, "subsamples": {}}

    for sname, is_red, is_disc, lgm, re_kpc in subsamples:
        results["subsamples"][sname] = {}
        for iz, z in enumerate(z_slices):
            a1_in = float(ma.galaxy_alignment_amplitudes(is_red, is_disc, lgm, re_kpc, z, params)[0])
            c1_in = float(alignments.nla_amplitude(cosmo, jnp.asarray([z]), a_ia=a1_in)[0])
            d_z = float(theory.linear_growth(cosmo, jnp.asarray([z]))[0])

            wgp_fast_runs, wgp_oracle_runs, wgx_oracle_runs = [], [], []
            a1_rec_fast_runs, a1_rec_oracle_runs, a1_rec_analytic_runs = [], [], []

            for ir in range(n_real):
                key = jax.random.PRNGKey(1000 * iz + 17 * ir + 3)
                k_lat, k_orb = jax.random.split(key)
                lat = jax.random.normal(k_lat, (n_grid, n_grid, n_grid), dtype=jnp.float64)
                delta0 = nbody.linear_field(lat, box_size, jnp.asarray(k_grid), jnp.asarray(pk0))
                lag = nbody.lagrangian_fields(delta0, box_size, operators=("delta", "s"))
                # Scale to redshift z
                delta_z = np.asarray(lag[..., 0]) * d_z
                s_z = np.asarray(lag[..., 1:6]) * d_z  # (xx, yy, xy, xz, yz)
                s_zz = -(s_z[..., 0] + s_z[..., 1])

                # Fast deterministic intrinsic shear (x=East, y=North)
                t1 = s_z[..., 0] - s_z[..., 1]
                t2 = 2.0 * s_z[..., 2]
                g1_fast, g2_fast = ma.morphology_intrinsic_shear(
                    cosmo, jnp.full(n_cells, z),
                    jnp.full(n_cells, is_red), jnp.full(n_cells, is_disc),
                    jnp.full(n_cells, lgm), jnp.full(n_cells, re_kpc),
                    jnp.asarray(t1.ravel()), jnp.asarray(t2.ravel()),
                    params=params,
                )
                g1_fast = np.asarray(g1_fast).reshape(n_grid, n_grid, n_grid)
                g2_fast = np.asarray(g2_fast).reshape(n_grid, n_grid, n_grid)

                # 3D physical oracle: pack tensor in (radial=z, east=x, north=y) order for (ra=0, dec=0)
                # At (ra=0, dec=0): radial=axis0, east=axis1, north=axis2.
                # So axis0=z, axis1=x, axis2=y -> packed (zz, xx, yy, xz, yz, xy)!
                s_packed = np.stack([
                    s_zz.ravel(), s_z[..., 0].ravel(), s_z[..., 1].ravel(),
                    s_z[..., 3].ravel(), s_z[..., 4].ravel(), s_z[..., 2].ravel(),
                ], axis=-1)
                if sname == "null_random":
                    e1_o, e2_o, _ = ma.draw_disc_spin_shapes(
                        ra0, dec0, jnp.asarray(s_packed), jnp.zeros(n_cells), k_orb, q0=params.disc_q0
                    )
                else:
                    e1_o, e2_o = ma.sample_morphology_shapes(
                        cosmo, ra0, dec0, jnp.full(n_cells, z), jnp.asarray(s_packed),
                        jnp.full(n_cells, bool(is_red)), jnp.full(n_cells, bool(is_disc)),
                        jnp.full(n_cells, lgm), jnp.full(n_cells, re_kpc),
                        k_orb, params=params,
                    )
                e1_o = np.asarray(e1_o).reshape(n_grid, n_grid, n_grid)
                e2_o = np.asarray(e2_o).reshape(n_grid, n_grid, n_grid)

                # Measure projected w_g+(r_p) and template
                rp_m, wgp_f, _ = measure_projected_wgp_box(delta_z, g1_fast, g2_fast, box_size, rp_edges, pi_max)
                _, wgp_o, wgx_o = measure_projected_wgp_box(delta_z, e1_o, e2_o, box_size, rp_edges, pi_max)
                # Unit A1 = 1 template on this exact box realisation
                c1_unit = float(alignments.nla_amplitude(cosmo, jnp.asarray([z]), a_ia=1.0)[0])
                w_tmpl = (-c1_unit) * measure_box_theory_template(delta_z, s_z, box_size, rp_edges, pi_max)

                wgp_fast_runs.append(wgp_f)
                wgp_oracle_runs.append(wgp_o)
                wgx_oracle_runs.append(wgx_o)

                # Least-squares amplitude fit against the box template (removes box CV)
                a1_rec_fast_runs.append(float(np.dot(wgp_f, w_tmpl) / np.dot(w_tmpl, w_tmpl)))
                a1_rec_oracle_runs.append(float(np.dot(wgp_o, w_tmpl) / np.dot(w_tmpl, w_tmpl)))

                # Also fit against analytic linear-theory w_g+(r_p)
                w_an_unit = analytic_wgp_theory(cosmo, z, 1.0, rp_m, k_grid, pk0, pi_max)
                a1_rec_analytic_runs.append(float(np.dot(wgp_o, w_an_unit) / np.dot(w_an_unit, w_an_unit)))

            wgp_f_arr = np.array(wgp_fast_runs)
            wgp_o_arr = np.array(wgp_oracle_runs)
            wgx_o_arr = np.array(wgx_oracle_runs)
            w_an = analytic_wgp_theory(cosmo, z, a1_in, rp_m, k_grid, pk0, pi_max)

            rec = {
                "a1_input": a1_in,
                "rp_mpc": rp_m.tolist(),
                "wgp_fast_mean": np.mean(wgp_f_arr, axis=0).tolist(),
                "wgp_oracle_mean": np.mean(wgp_o_arr, axis=0).tolist(),
                "wgp_oracle_se": (np.std(wgp_o_arr, axis=0, ddof=1) / np.sqrt(n_real)).tolist(),
                "wgx_oracle_mean": np.mean(wgx_o_arr, axis=0).tolist(),
                "wgx_oracle_se": (np.std(wgx_o_arr, axis=0, ddof=1) / np.sqrt(n_real)).tolist(),
                "wgp_analytic": w_an.tolist(),
                "a1_rec_fast_mean": float(np.mean(a1_rec_fast_runs)),
                "a1_rec_oracle_mean": float(np.mean(a1_rec_oracle_runs)),
                "a1_rec_oracle_se": float(np.std(a1_rec_oracle_runs, ddof=1) / np.sqrt(n_real)),
                "a1_rec_analytic_mean": float(np.mean(a1_rec_analytic_runs)),
                "a1_rec_analytic_se": float(np.std(a1_rec_analytic_runs, ddof=1) / np.sqrt(n_real)),
            }
            results["subsamples"][sname][f"z={z:.2f}"] = rec
            print(
                f"{sname:16s} z={z:.2f} | A1_in={a1_in:+6.2f} | "
                f"fast={rec['a1_rec_fast_mean']:+6.2f} | "
                f"3D_oracle={rec['a1_rec_oracle_mean']:+6.2f} +/- {rec['a1_rec_oracle_se']:.2f} | "
                f"analytic={rec['a1_rec_analytic_mean']:+6.2f} +/- {rec['a1_rec_analytic_se']:.2f}",
                flush=True,
            )

    out_path = OUT_DIR / "lsx_recovery.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    run()
