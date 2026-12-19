"""Reconciled sigma(S8) evaluation with correlated m prior (fixed and scaled).

Implements the reconciled UNIONS shear calibration prior from
``unions/shapes/shear-calibration/one-m-across-sims-and-fleets``:
- sigma_m = 9e-3 per tomographic bin, correlation rho = 0.7 across bins,
  composed in quadrature of:
  - real-sky / dark-rc2-minus-Balrog component: 6e-3
  - blend-carried calibration systematics (neighbour-z 5e-3, seeing 3e-3,
    clustering 3e-3 -> sqrt(43) = 6.557e-3)
  - simulation statistics: 1e-3
  (sqrt(6^2 + 5^2 + 3^2 + 3^2 + 1^2) = sqrt(80) = 8.944e-3 ~ 9e-3).

Evaluates both:
1. ``fixed``: reconciled prior held fixed at (9e-3, rho=0.7).
2. ``scaled``: prior width scaled by the measured change in the blend
   contribution ``f_blend * |m_blend - m_iso|`` and the dark-rc2 minus Balrog
   difference ``|m_dark - m_balrog|`` relative to release weights.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..s8_map import S8ResponseMap
from ..schema import Z_BIN_NAMES

RECONCILED_SIGMA_M = 0.009
RECONCILED_RHO_M = 0.7
# Quadrature decomposition from one-m-across-sims-and-fleets (sum^2 = 80e-6; rescaled to 9e-3 exact).
_SCALE_TO_9 = RECONCILED_SIGMA_M / np.sqrt(80.0e-6)
SIGMA_M_REAL_SKY = 6.0e-3 * _SCALE_TO_9
SIGMA_M_BLEND_SYS = np.sqrt(43.0) * 1.0e-3 * _SCALE_TO_9
SIGMA_M_STAT = 1.0e-3 * _SCALE_TO_9


def predict_s8_correlated(
    s8_map: S8ResponseMap,
    result: dict[str, Any],
    release_result: dict[str, Any],
    *,
    sigma_m: float | np.ndarray = RECONCILED_SIGMA_M,
    rho_m: float = RECONCILED_RHO_M,
    mode: str = "3x2pt",
) -> dict[str, Any]:
    """Evaluate sigma(S8) from ``S8ResponseMap`` with a correlated 4x4 m prior."""
    md = s8_map._modes[mode]
    ne = np.array([result["bins"][b]["n_eff"] for b in Z_BIN_NAMES], dtype=np.float64)
    sg = np.array([result["bins"][b]["sigma_gamma"] for b in Z_BIN_NAMES], dtype=np.float64)
    ne_ref = np.array([release_result["bins"][b]["n_eff"] for b in Z_BIN_NAMES], dtype=np.float64)
    sg_ref = np.array(
        [release_result["bins"][b]["sigma_gamma"] for b in Z_BIN_NAMES], dtype=np.float64
    )

    s = (sg * sg / ne) / (sg_ref * sg_ref / ne_ref)
    lns = np.log(s)
    f_data = (
        md["F_data_fid"]
        + np.einsum("i,ijk->jk", lns, md["dF_d_lns"])
        + 0.5 * np.einsum("i,j,ijkl->kl", lns, lns, md["H_F_lns"])
    )
    f_data = 0.5 * (f_data + f_data.T)

    sm = np.broadcast_to(np.asarray(sigma_m, dtype=np.float64), (4,)).copy()
    corr = rho_m * np.ones((4, 4), dtype=np.float64) + (1.0 - rho_m) * np.eye(4, dtype=np.float64)
    cov_m = np.outer(sm, sm) * corr
    prec_m = np.linalg.inv(cov_m)

    p_mat = np.diag(md["P_other_diag"].copy())
    m_idx = md["m_param_indices"]
    for a, ia in enumerate(m_idx):
        for b, ib in enumerate(m_idx):
            p_mat[ia, ib] = prec_m[a, b]

    cov_theta = np.linalg.inv(f_data + p_mat)
    d_s8 = md["d_s8_dtheta"]
    sigma_s8 = float(np.sqrt(d_s8 @ cov_theta @ d_s8))

    # Fiducial release sigma(S8) under the baseline reconciled prior (9e-3, rho=0.7)
    cov_m_ref = (RECONCILED_SIGMA_M**2) * corr
    prec_m_ref = np.linalg.inv(cov_m_ref)
    p_ref = np.diag(md["P_other_diag"].copy())
    for a, ia in enumerate(m_idx):
        for b, ib in enumerate(m_idx):
            p_ref[ia, ib] = prec_m_ref[a, b]
    sigma_s8_ref = float(np.sqrt(d_s8 @ np.linalg.inv(md["F_data_fid"] + p_ref) @ d_s8))

    return {
        "mode": mode,
        "sigma_s8": sigma_s8,
        "sigma_s8_release_ref": sigma_s8_ref,
        "delta_sigma_s8_pct": float((sigma_s8 / sigma_s8_ref - 1.0) * 100.0),
        "sigma_m": sm.tolist(),
        "rho_m": float(rho_m),
        "noise_scale_s": s.tolist(),
    }


def blend_contribution(res: dict[str, Any]) -> float:
    """Measured blend-carried shear bias ``f_blend * |m_blend - m_iso|``."""
    f_b = float(res["overall"]["weighted_blend_fraction"])
    m_b = float(res["diagnostics"]["blended"]["m"])
    m_i = float(res["diagnostics"]["isolated"]["m"])
    return float(f_b * abs(m_b - m_i))


def evaluate_s8_pair(
    s8_map: S8ResponseMap,
    dark_res: dict[str, Any],
    dark_rel: dict[str, Any],
    balrog_res: dict[str, Any] | None,
    balrog_rel: dict[str, Any] | None,
    *,
    mode: str = "3x2pt",
) -> dict[str, Any]:
    """Compute fixed-prior and scaled-prior reconciled sigma(S8) for one rung."""
    fixed = predict_s8_correlated(
        s8_map, dark_res, dark_rel, sigma_m=RECONCILED_SIGMA_M, rho_m=RECONCILED_RHO_M, mode=mode
    )

    bc_cand = blend_contribution(dark_res)
    bc_rel = blend_contribution(dark_rel)
    r_blend = bc_cand / max(bc_rel, 1e-9)

    if balrog_res is not None and balrog_rel is not None:
        gap_cand = abs(float(dark_res["overall"]["m"]) - float(balrog_res["overall"]["m"]))
        gap_rel = abs(float(dark_rel["overall"]["m"]) - float(balrog_rel["overall"]["m"]))
        r_sky = gap_cand / max(gap_rel, 1e-9)
    else:
        gap_cand = float("nan")
        gap_rel = float("nan")
        r_sky = 1.0

    info_ratio = float(dark_res["overall"]["shear_info"]) / max(
        float(dark_rel["overall"]["shear_info"]), 1e-30
    )
    r_stat = 1.0 / np.sqrt(max(info_ratio, 1e-6))

    sigma_m_scaled = float(
        np.sqrt(
            (SIGMA_M_REAL_SKY * r_sky) ** 2
            + (SIGMA_M_BLEND_SYS * r_blend) ** 2
            + (SIGMA_M_STAT * r_stat) ** 2
        )
    )
    scaled = predict_s8_correlated(
        s8_map, dark_res, dark_rel, sigma_m=sigma_m_scaled, rho_m=RECONCILED_RHO_M, mode=mode
    )
    return {
        "fixed": fixed,
        "scaled": {
            **scaled,
            "blend_contrib": bc_cand,
            "blend_contrib_ratio": r_blend,
            "dark_minus_balrog": gap_cand,
            "dark_minus_balrog_ratio": r_sky,
            "sigma_m_scaled": sigma_m_scaled,
        },
        "referee_diag_001": s8_map.from_scorer(
            dark_res, dark_rel, m_prior=0.01, delta_m=None, mode=mode
        ),
    }
