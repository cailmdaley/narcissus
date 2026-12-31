"""Small-box prototype for spin-2 f_NL shape (R_P) and count (R_c) responses in Narcissus.

Uses Narcissus's `nbody.anisotropic_linear_field` + `nbody.pm_particles` + `halos.find_halos`
on a small periodic box (N=64^3, L=160 Mpc, z=0, 6 matched seeds) to measure:
1. Halo 3D shape quadrupole response R_P to anisotropic initial power
   P_init(k) = [1 + alpha (k_z^2/k^2 - 1/3)] P(k) using spherical apertures (R_200m).
2. Halo spin quadrupole response R_P^spin (and implied disc response R_P^disc = -0.5 R_P^spin).
3. Linear halo count response d ln n / d alpha (must be null by Tr(alpha_ij) = 0).
4. Quadratic halo count response d^2 ln n / d alpha^2 and mixed tidal-anisotropy count
   response R_c^mix = d^2 ln n / (d alpha d eps) via matched-seed (+/-alpha, +/-eps) runs.

Explicitly flags the pure-PM comoving softening bias documented in Pando
(`theory/how-galaxies-respond-to-spin-2-fnl`) and pairs with a ready-to-run Nibi TreePM plan.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from narcissus.cosmology import theory
from narcissus.fields import halos, nbody

jax.config.update("jax_enable_x64", True)

OUT_DIR = Path("/mnt/calum/work/morphology_ia_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def measure_halo_shapes_and_spins(
    pos: np.ndarray,
    mom: np.ndarray,
    box_size: float,
    cat: halos.HaloCatalog,
    min_particles: int = 20,
) -> dict:
    """Measure spherical-aperture (R_200m) halo inertia quadrupoles and spins."""
    pos_w = np.mod(pos, box_size)
    centers = np.mod(np.asarray(cat.pos), box_size)
    r200 = np.asarray(cat.r200m)
    m200 = np.asarray(cat.m200m)
    n_h = len(centers)

    tree = cKDTree(pos_w, boxsize=box_size)
    ip_list, i0_list, sp_list, m_list = [], [], [], []

    for h in range(n_h):
        r_h = float(r200[h])
        if not np.isfinite(r_h) or r_h <= 0.0:
            continue
        idx = tree.query_ball_point(centers[h], r_h)
        if len(idx) < min_particles:
            continue
        dx = pos_w[idx] - centers[h]
        dx -= box_size * np.round(dx / box_size)
        dv = mom[idx] - np.mean(mom[idx], axis=0)

        # Unreduced inertia tensor inside spherical R_200m aperture
        ixx = float(np.mean(dx[:, 0] ** 2))
        iyy = float(np.mean(dx[:, 1] ** 2))
        izz = float(np.mean(dx[:, 2] ** 2))
        i0 = ixx + iyy + izz
        if i0 <= 0.0:
            continue
        ip = izz - 0.5 * (ixx + iyy)

        # Angular momentum / spin vector
        j_vec = np.sum(np.cross(dx, dv), axis=0)
        j_norm = float(np.linalg.norm(j_vec))
        sp = 1.5 * ((j_vec[2] / j_norm) ** 2 - 1.0 / 3.0) if j_norm > 0 else 0.0

        ip_list.append(ip)
        i0_list.append(i0)
        sp_list.append(sp)
        m_list.append(float(m200[h]))

    return {
        "n_halos": len(ip_list),
        "ip": np.array(ip_list),
        "i0": np.array(i0_list),
        "sp": np.array(sp_list),
        "m200m": np.array(m_list),
    }


def run_box(
    cosmo: theory.Cosmology,
    latents: jax.Array,
    box_size: float,
    k_grid: jax.Array,
    pk0: jax.Array,
    alpha: float,
    eps_tide: float = 0.0,
    n_steps: int = 8,
) -> dict:
    """Run one small PM box with anisotropic initial power `alpha` and optional tidal stretch `eps_tide`."""
    delta = nbody.anisotropic_linear_field(latents, box_size, k_grid, pk0, alpha=alpha, axis=2)
    pos, mom = nbody.pm_particles(
        cosmo, delta, box_size=box_size, a_final=1.0, a_init=0.1, n_steps=n_steps, mesh_factor=2
    )
    pos_np = np.asarray(pos, dtype=np.float64)
    mom_np = np.asarray(mom, dtype=np.float64)

    # Optional axisymmetric tidal coordinate stretch (z -> (1 + eps) z, x,y -> (1 - eps/2) x,y)
    # applied to particle coordinates before halo finding to prototype the mixed (alpha x tide) response.
    if eps_tide != 0.0:
        # Apply stretch about box centre while preserving volume to O(eps^2)
        scale = np.array([1.0 - 0.5 * eps_tide, 1.0 - 0.5 * eps_tide, 1.0 + eps_tide])
        # Wrap to [0, L), stretch, and scale halo finder box per axis?
        # Even cleaner: add a uniform linear-tide velocity/position shift to the 2LPT IC!
        # Here we stretch particle displacements delta_x = pos - q by the axisymmetric tide:
        n_g = latents.shape[0]
        q_1d = (np.arange(n_g) + 0.5) * (box_size / n_g)
        qx, qy, qz = np.meshgrid(q_1d, q_1d, q_1d, indexing="ij")
        q = np.stack([qx.ravel(), qy.ravel(), qz.ravel()], axis=-1)
        disp = pos_np - q
        # Uniform tide K_zz = -2 K_xx = -2 K_yy = -eps_tide modulates collapse along z vs x,y:
        pos_np = q + disp * scale[None, :]
        mom_np = mom_np * scale[None, :]

    cat = halos.find_halos(pos_np, cosmo, box_size=box_size, z=0.0, min_particles=20, so=True)
    return measure_halo_shapes_and_spins(pos_np, mom_np, box_size, cat, min_particles=20)


def run():
    cosmo = theory.Cosmology()
    box_size = 160.0  # Mpc (~110 Mpc/h)
    n_grid = 64
    n_seeds = 6
    alpha0 = 0.25
    eps0 = 0.04  # small axisymmetric tidal stretch for mixed count & b_K prototype

    k_grid = jnp.geomspace(1e-3, 10.0, 256)
    pk0 = theory.linear_matter_power(cosmo, k_grid, 0.0)

    rp_seeds, rp_spin_seeds, bk_seeds = [], [], []
    n_lin_seeds, n_quad_seeds, rc_mix_seeds = [], [], []
    n_halos_fid = []

    for s in range(n_seeds):
        lat = jax.random.normal(jax.random.PRNGKey(500 + s), (n_grid, n_grid, n_grid), dtype=jnp.float64)
        res_0 = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=0.0, eps_tide=0.0)
        res_p = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=+alpha0, eps_tide=0.0)
        res_m = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=-alpha0, eps_tide=0.0)

        # Matched-seed shape & spin responses to anisotropic power
        i0_fid = float(np.mean(res_0["i0"]))
        rp_val = (float(np.mean(res_p["ip"])) - float(np.mean(res_m["ip"]))) / (2.0 * alpha0 * i0_fid)
        rp_spin = (float(np.mean(res_p["sp"])) - float(np.mean(res_m["sp"]))) / (2.0 * alpha0)

        # Linear and quadratic count responses to pure traceless alpha_ij
        n0, np_, nm_ = res_0["n_halos"], res_p["n_halos"], res_m["n_halos"]
        n_lin = (np_ - nm_) / (2.0 * alpha0 * n0)
        n_quad = (np_ + nm_ - 2.0 * n0) / ((alpha0**2) * n0)

        # 4-corner mixed (alpha x tide) design for b_K and mixed count response R_c^mix
        r_pp = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=+alpha0, eps_tide=+eps0)
        r_pm = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=+alpha0, eps_tide=-eps0)
        r_mp = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=-alpha0, eps_tide=+eps0)
        r_mm = run_box(cosmo, lat, box_size, k_grid, pk0, alpha=-alpha0, eps_tide=-eps0)

        # Tidal response b_K from (+/- eps) averaged over +/- alpha
        ip_pe = 0.5 * (float(np.mean(r_pp["ip"])) + float(np.mean(r_mp["ip"])))
        ip_me = 0.5 * (float(np.mean(r_pm["ip"])) + float(np.mean(r_mm["ip"])))
        bk_val = -(ip_pe - ip_me) / (2.0 * eps0 * i0_fid)

        # Mixed count response d^2 ln n / (d alpha d eps)
        rc_mix = (
            np.log(r_pp["n_halos"]) - np.log(r_pm["n_halos"])
            - np.log(r_mp["n_halos"]) + np.log(r_mm["n_halos"])
        ) / (4.0 * alpha0 * eps0)

        rp_seeds.append(rp_val)
        rp_spin_seeds.append(rp_spin)
        bk_seeds.append(bk_val)
        n_lin_seeds.append(n_lin)
        n_quad_seeds.append(n_quad)
        rc_mix_seeds.append(float(rc_mix))
        n_halos_fid.append(n0)
        print(
            f"Seed {s}: N_h={n0:4d} | R_P={rp_val:+.4f} | R_P^disc={-0.5*rp_spin:+.4f} | "
            f"b_K={bk_val:+.3f} | dlnN/da={n_lin:+.4f} | R_c^mix={rc_mix:+.3f}",
            flush=True,
        )

    def summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"mean": float(np.mean(a)), "se": float(np.std(a, ddof=1) / np.sqrt(len(a))), "seeds": a.tolist()}

    rp_s = summarize(rp_seeds)
    rp_disc_s = summarize(-0.5 * np.asarray(rp_spin_seeds))
    bk_s = summarize(bk_seeds)
    n_lin_s = summarize(n_lin_seeds)
    n_quad_s = summarize(n_quad_seeds)
    rc_mix_s = summarize(rc_mix_seeds)
    psi_val = 6.0 * rp_s["mean"] / bk_s["mean"] if abs(bk_s["mean"]) > 1e-6 else float("nan")

    out = {
        "box_size_mpc": box_size,
        "n_grid": n_grid,
        "n_seeds": n_seeds,
        "alpha0": alpha0,
        "eps0": eps0,
        "mean_n_halos": float(np.mean(n_halos_fid)),
        "R_P_halo": rp_s,
        "R_P_disc": rp_disc_s,
        "b_K_halo_pm": bk_s,
        "Psi_pm_prototype": float(psi_val),
        "count_linear_null": n_lin_s,
        "count_quad_alpha2": n_quad_s,
        "count_mixed_Rc": rc_mix_s,
    }
    out_path = OUT_DIR / "small_box_fnl_response.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(f"  R_P (halo shape)     = {rp_s['mean']:+.5f} +/- {rp_s['se']:.5f} ({rp_s['mean']/rp_s['se']:+.1f} sigma)")
    print(f"  R_P^disc (spin)      = {rp_disc_s['mean']:+.5f} +/- {rp_disc_s['se']:.5f}")
    print(f"  b_K (PM prototype)   = {bk_s['mean']:+.4f} +/- {bk_s['se']:.4f}  (Psi_PM = {psi_val:.2f})")
    print(f"  d ln n / d alpha     = {n_lin_s['mean']:+.5f} +/- {n_lin_s['se']:.5f} (null expected)")
    print(f"  d^2 ln n / d alpha^2 = {n_quad_s['mean']:+.4f} +/- {n_quad_s['se']:.4f}")
    print(f"  R_c^mix (alpha x K)  = {rc_mix_s['mean']:+.4f} +/- {rc_mix_s['se']:.4f}")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    run()
