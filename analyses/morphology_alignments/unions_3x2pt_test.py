"""Noiseless UNIONS 3x2pt test of Calum's headline IA model (per-bin free A1, free b_TA, A2=0)
against the Narcissus morphology-dependent alignment model.

Strictly blinded: uses only noiseless theory vectors and the public Gaussian
covariance from `/mnt/calum/work/unions_3x2pt_ia_choice/`. Never opens any real
UNIONS data vector or blind file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Reuse the verified independent harmonic-space 3x2pt engine (pyccl + CAMB HMCode2020 + TATT)
IA_CHOICE_DIR = Path("/mnt/calum/work/unions_3x2pt_ia_choice")
sys.path.insert(0, str(IA_CHOICE_DIR))

import engine as E
import fit as Fm

OUT_DIR = Path("/mnt/calum/work/morphology_ia_work")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# UNIONS v2.0.1 source-bin properties recorded in Pando:
# - ZMEAN from unions_3x2pt_ia_choice/run_truths.py (ELAIS-N1 calibrated means)
# - f_red = 1 - blue_share from intrinsic_alignments/size-alignment-paper/unions-blue-sources-straddle-the-crossing
# - R_e medians of UNIONS blue sources [3.3, 4.1, 4.7, 5.3] kpc from the same fiber
ZMEAN = np.array([0.354, 0.496, 0.643, 0.941])
F_RED = np.array([0.15, 0.21, 0.12, 0.10])
BLUE_RE_MED_KPC = np.array([3.3, 4.1, 4.7, 5.3])
# Log10(R_e) scatter matching the recorded fractions below 4.1 / 4.6 / 5.2 kpc in Pando
BLUE_SIGMA_LOG10_RE = 0.20
# Typical UNIONS faint-source stellar masses (below the 11.2 red knee)
RED_LOGM = np.array([10.55, 10.65, 10.75, 10.85])
BLUE_LOGM = np.array([10.10, 10.25, 10.35, 10.45])


def compute_morphology_bin_amplitudes(
    *,
    red_a1_floor: float = 3.0,
    blue_size_slope: float = -7.5,
    blue_r0_kpc: float = 4.6,
    blue_r0_mass_slope: float = 0.08,
    blue_logm_pivot: float = 10.3,
    blue_a1_clip: float = 6.0,
    red_b_ta: float = 1.0,
    blue_b_ta: float = -0.4,
    red_disc_frac: float = 0.15,
) -> dict:
    """Integrate the LSx-calibrated morphology IA law over UNIONS source-bin distributions."""
    rng = np.random.default_rng(42)
    n_mc = 50_000

    a1_blue = np.zeros(4)
    a1_red = np.zeros(4)
    a1_eff = np.zeros(4)
    a1d_eff = np.zeros(4)
    b_ta_eff = np.zeros(4)

    for b in range(4):
        # Blue discs: log-normal R_e distribution about BLUE_RE_MED_KPC[b]
        re_b = BLUE_RE_MED_KPC[b] * 10.0 ** rng.normal(0.0, BLUE_SIGMA_LOG10_RE, n_mc)
        log_r0 = np.log10(blue_r0_kpc) + blue_r0_mass_slope * (BLUE_LOGM[b] - blue_logm_pivot)
        raw_b = blue_size_slope * (np.log10(np.maximum(re_b, 0.1)) - log_r0)
        a1_b_samples = blue_a1_clip * np.tanh(raw_b / blue_a1_clip)
        a1_blue[b] = float(np.mean(a1_b_samples))

        # Red galaxies: (1 - red_disc_frac) red spheroids + red_disc_frac red discs
        # Spheroid stellar mass distribution (sigma = 0.30 dex around RED_LOGM[b])
        lgm_r = rng.normal(RED_LOGM[b], 0.30, n_mc)
        x = (lgm_r - 11.18) / 0.14
        excess = np.logaddexp(0.0, x)
        a1_rsph = red_a1_floor + 0.88 * (excess ** 1.85)
        a1_red_sph_mean = float(np.mean(a1_rsph))
        a1_red[b] = (1.0 - red_disc_frac) * a1_red_sph_mean + red_disc_frac * a1_blue[b]

        fr = F_RED[b]
        a1_eff[b] = fr * a1_red[b] + (1.0 - fr) * a1_blue[b]
        a1d_r = (1.0 - red_disc_frac) * red_b_ta * a1_red_sph_mean + red_disc_frac * blue_b_ta * a1_blue[b]
        a1d_b = blue_b_ta * a1_blue[b]
        a1d_eff[b] = fr * a1d_r + (1.0 - fr) * a1d_b
        b_ta_eff[b] = a1d_eff[b] / a1_eff[b] if abs(a1_eff[b]) > 1e-4 else 0.0

    # Global effective b_TA weighted by A1_eff^2 (dominant GI/II leverage)
    b_ta_global = float(np.sum(a1_eff * a1d_eff) / np.sum(a1_eff**2))
    return {
        "z_mean": ZMEAN.tolist(),
        "f_red": F_RED.tolist(),
        "blue_re_med_kpc": BLUE_RE_MED_KPC.tolist(),
        "a1_red": a1_red.tolist(),
        "a1_blue": a1_blue.tolist(),
        "a1_eff": a1_eff.tolist(),
        "a1d_eff": a1d_eff.tolist(),
        "b_ta_eff": b_ta_eff.tolist(),
        "b_ta_global": b_ta_global,
    }


def estimate_oracle_emergent_a2(a1_bins: np.ndarray, z_bins: np.ndarray, sigma_s: float = 0.8) -> np.ndarray:
    """Measure the effective quadratic A2 induced by nonlinear 3D spin/spheroid projection on S^2.

    For unit-normalised 3D vectors v = (I + lam s) u / ||(I + lam s) u||, expanding
    to second order in (lam s) yields a traceless quadratic term proportional to
    (lam^2) (s_ik s_kj - tr(s^2) delta_ij / 3). Here we measure it directly by Monte Carlo
    regression of the exact 3D projection against (t1, t2) and (q1, q2) for Gaussian 3D tidal
    tensors with RMS `sigma_s` typical of quasi-linear scales (k ~ 0.1-0.3 h/Mpc).
    """
    rng = np.random.default_rng(123)
    n = 120_000
    # Draw isotropic traceless symmetric 3x3 tidal tensors with RMS s_ij ~ sigma_s
    g = rng.normal(0.0, sigma_s / np.sqrt(2.0), (n, 3, 3))
    s = 0.5 * (g + np.swapaxes(g, -1, -2))
    tr = np.trace(s, axis1=-2, axis2=-1) / 3.0
    s[:, 0, 0] -= tr
    s[:, 1, 1] -= tr
    s[:, 2, 2] -= tr

    # Sky plane = (x, y), LOS = z
    t1 = s[:, 0, 0] - s[:, 1, 1]
    t2 = 2.0 * s[:, 0, 1]
    s2 = np.einsum("nik,nkj->nij", s, s)
    tr2 = np.trace(s2, axis1=-2, axis2=-1) / 3.0
    q_mat = s2.copy()
    q_mat[:, 0, 0] -= tr2
    q_mat[:, 1, 1] -= tr2
    q_mat[:, 2, 2] -= tr2
    q1 = q_mat[:, 0, 0] - q_mat[:, 1, 1]
    q2 = 2.0 * q_mat[:, 0, 1]

    # Exact K_disc(0.20)
    gx, gw = np.polynomial.legendre.leggauss(16)
    mu_n, w_n = 0.5 * (gx + 1.0), 0.5 * gw
    q0 = 0.20
    qp = np.sqrt(mu_n**2 + q0**2 * (1.0 - mu_n**2))
    k_disc = float(np.sum(w_n * ((1.0 - qp) / (1.0 + qp)) * (1.0 - mu_n**2)))

    # Draw isotropic u vectors and 90-deg rotated pairs around LOS (z) to cancel linear shape noise
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    u_rot = np.stack([-u[:, 1], u[:, 0], u[:, 2]], axis=-1)

    c1_rho_crit_om = 0.0134 * 0.315  # C1_RHO_CRIT * Omega_m
    a2_eff = np.zeros(len(a1_bins))
    for b, (a1, z) in enumerate(zip(a1_bins, z_bins)):
        # Approximate D(z) for scaling c1 -> c2 -> A2
        d_z = 1.0 / (1.0 + z) ** 0.78
        c1 = -a1 * c1_rho_crit_om / d_z
        lam = -(4.0 / (3.0 * k_disc)) * c1

        def proj_disc(u_vec):
            v = u_vec + lam * np.einsum("nij,nj->ni", s, u_vec)
            j = v / np.linalg.norm(v, axis=-1, keepdims=True)
            mu = np.abs(j[:, 2])
            q_p = np.sqrt(mu**2 + q0**2 * (1.0 - mu**2))
            e_m = (1.0 - q_p) / (1.0 + q_p)
            p2 = j[:, 0] ** 2 + j[:, 1] ** 2
            safe = np.where(p2 > 1e-30, p2, 1.0)
            return (
                -e_m * np.where(p2 > 1e-30, (j[:, 0] ** 2 - j[:, 1] ** 2) / safe, 0.0),
                -e_m * np.where(p2 > 1e-30, 2.0 * j[:, 0] * j[:, 1] / safe, 0.0),
            )

        e1a, e2a = proj_disc(u)
        e1b, e2b = proj_disc(u_rot)
        e1 = 0.5 * (e1a + e1b)
        e2 = 0.5 * (e2a + e2b)
        # Regress onto [t, q] jointly
        X = np.column_stack([np.concatenate([t1, t2]), np.concatenate([q1, q2])])
        y = np.concatenate([e1, e2])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        c2_hat = float(coef[1])
        # Convert c2_hat to CCL A2 = c2 * D(z)^2 / (5 * C1_RHO_CRIT * Omega_m)
        a2_eff[b] = c2_hat * (d_z**2) / (5.0 * c1_rho_crit_om)
    return a2_eff


def nuisance_truth(th):
    p = dict(th.fid)
    for l in range(E.N_LENS):
        p[f"b_{l}"] = E.LENS_BIAS[l]
        p[f"s_{l}"] = E.LENS_MAG[l]
    for k in range(9):
        p[f"u_{k}"] = 0.0
    for s in range(4):
        p[f"m_{s}"] = E.M_MEAN[s]
    return p


def run():
    mix = compute_morphology_bin_amplitudes()
    a1_eff = np.array(mix["a1_eff"])
    b_ta_g = mix["b_ta_global"]
    a2_oracle = estimate_oracle_emergent_a2(a1_eff, ZMEAN, sigma_s=0.8)
    a2_oracle_mean = float(np.mean(a2_oracle))

    print("=== UNIONS source-bin morphology IA amplitudes ===", flush=True)
    for b in range(4):
        print(
            f"  Bin {b+1} (z={ZMEAN[b]:.3f}, f_red={F_RED[b]:.2f}, R_e={BLUE_RE_MED_KPC[b]:.1f} kpc): "
            f"A1_red={mix['a1_red'][b]:+.2f}, A1_blue={mix['a1_blue'][b]:+.2f} -> "
            f"A1_eff={a1_eff[b]:+.3f}, b_TA_eff={mix['b_ta_eff'][b]:+.2f}, A2_oracle={a2_oracle[b]:+.4f}",
            flush=True,
        )
    print(f"  Global b_TA_eff = {b_ta_g:+.3f}, mean A2_oracle = {a2_oracle_mean:+.4f}", flush=True)

    # Set up strictly blinded noiseless UNIONS 3x2pt harmonic-space engine (`first` cuts)
    th = E.Theory("first")
    base = nuisance_truth(th)
    cf = IA_CHOICE_DIR / "cov_ref_first.npy"
    C = np.load(cf)
    U = th.white_templates()
    prec = E.marginalized_precision(C, U)
    S8_true, Om_true = th.s8_om(base)

    # Four noiseless truths built from our morphology-dependent model:
    # 1. Pure linear morphology mix (A2 = 0, b_TA = b_ta_g)
    # 2. Morphology mix + 3D oracle-emergent quadratic A2 (from nonlinear S^2 spin projection)
    # 3. Morphology mix + modest blue-disc TTT (A2_blue = -0.3 -> A2_eff ~ -0.26)
    # 4. Stress test: Morphology mix + strong blue-disc TTT (A2_blue = -0.6 -> A2_eff ~ -0.52)
    a2_modest = float(np.mean((1.0 - F_RED) * (-0.30)))
    a2_strong = float(np.mean((1.0 - F_RED) * (-0.60)))

    truths = {
        "morph_linear_a2_0": dict(
            A_IA_0=a1_eff[0], A_IA_1=a1_eff[1], A_IA_2=a1_eff[2], A_IA_3=a1_eff[3],
            b_TA=b_ta_g, A2_IA=0.0, eta2_IA=0.0,
        ),
        "morph_oracle_a2": dict(
            A_IA_0=a1_eff[0], A_IA_1=a1_eff[1], A_IA_2=a1_eff[2], A_IA_3=a1_eff[3],
            b_TA=b_ta_g, A2_IA=a2_oracle_mean, eta2_IA=0.0,
        ),
        "morph_ttt_modest": dict(
            A_IA_0=a1_eff[0], A_IA_1=a1_eff[1], A_IA_2=a1_eff[2], A_IA_3=a1_eff[3],
            b_TA=b_ta_g, A2_IA=a2_modest, eta2_IA=0.0,
        ),
        "morph_ttt_strong": dict(
            A_IA_0=a1_eff[0], A_IA_1=a1_eff[1], A_IA_2=a1_eff[2], A_IA_3=a1_eff[3],
            b_TA=b_ta_g, A2_IA=a2_strong, eta2_IA=0.0,
        ),
    }

    # Fit Calum's headline model (M5: per-bin flat [-3, 3], free b_TA, A2=0)
    # AND full TATT (M4: per-bin flat [-3, 3], free b_TA, free A2, eta2) to see what TATT recovers!
    models = ["M5_perbinflat3_freebta_noA2", "M4_perbinflat3_freebta"]

    out = {
        "mix": mix,
        "a2_oracle_per_bin": a2_oracle.tolist(),
        "a2_oracle_mean": a2_oracle_mean,
        "S8_true": float(S8_true),
        "Om_true": float(Om_true),
        "fits": {},
    }

    for tname, tparams in truths.items():
        truth = dict(base, **tparams)
        d = th.vector(truth)
        out["fits"][tname] = {"truth_ia": tparams, "models": {}}

        for mname in models:
            mod_names = list(Fm.ia_model_params(mname)[0])
            start_ia = {k: v for k, v in tparams.items() if k in mod_names}
            start = dict(base, **start_ia)
            M = Fm.Model(th, mname, start, prec)
            x, c2d, c2p, J, dS8, dOm = M.fit(d)
            S8_map, Om_map = M.s8_om(x)
            F = M.fisher(J, box=True)
            cov = np.linalg.inv(F)
            sigS8 = float(np.sqrt(dS8 @ cov @ dS8))
            sigOm = float(np.sqrt(dOm @ cov @ dOm))
            sig = np.sqrt(np.diag(cov))

            dS8_sig = float((S8_map - S8_true) / sigS8)
            dOm_sig = float((Om_map - Om_true) / sigOm)
            ia_rec = {
                n: {"val": float(x[i]), "sig": float(sig[i])}
                for i, n in enumerate(M.names)
                if n.startswith(("A_IA", "b_TA", "A2_IA", "eta2_IA"))
            }
            out["fits"][tname]["models"][mname] = {
                "S8_map": float(S8_map),
                "sigS8": sigS8,
                "dS8_sigma": dS8_sig,
                "Om_map": float(Om_map),
                "sigOm": sigOm,
                "dOm_sigma": dOm_sig,
                "chi2_data": float(c2d),
                "ia_recovered": ia_rec,
            }
            a2_str = (
                f"A2={ia_rec['A2_IA']['val']:+.2f}+/-{ia_rec['A2_IA']['sig']:.2f}"
                if "A2_IA" in ia_rec else "A2=0(fixed)"
            )
            print(
                f"  [{tname:18s} | {mname:27s}] dS8={dS8_sig:+.3f} sigma (sig={sigS8:.4f}), "
                f"chi2={c2d:.3f}, b_TA={ia_rec['b_TA']['val']:+.2f}, {a2_str}",
                flush=True,
            )

    out_path = OUT_DIR / "unions_3x2pt_test.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    run()
