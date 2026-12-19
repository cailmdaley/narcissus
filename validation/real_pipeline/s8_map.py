"""Tabulated UNIONS 3x2pt / cosmic-shear Fisher map: (n_eff, sigma_gamma, m_prior, Delta m) -> (sigma(S8), Delta S8).

Built from ``papers/tomographic/3x2pt/forecast.py`` and ``fisher_bias`` on the
fiducial UNIONS harmonic 3x2pt CLOE-JAX likelihood (``cut="first"``). Every
input is directly measurable by ``scorer.py``; there are no typed-in penalty
terms.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .schema import Z_BIN_NAMES

RESPONSE_PATH = Path(__file__).with_name("s8_response.json")


def _as_vec4(x: float | Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(4, float(arr), dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(
            f"{name} must be a scalar or length-4 array, got shape {arr.shape}"
        )
    return arr


class S8ResponseMap:
    """Fast pure-NumPy Fisher response map for UNIONS 3x2pt and cosmic shear."""

    def __init__(self, path: Path = RESPONSE_PATH) -> None:
        self._raw = json.loads(Path(path).read_text())
        self.fiducial_survey = self._raw["fiducial_survey"]
        self.validity_range = self._raw["validity_range"]
        self._modes: dict[str, dict[str, Any]] = {}
        for mode_name, md in self._raw["modes"].items():
            self._modes[mode_name] = {
                "fiducial_sigma_s8": float(md["fiducial_sigma_s8"]),
                "m_param_indices": list(md["m_param_indices"]),
                "dS8_dm": np.asarray(md["dS8_dm"], dtype=np.float64),
                "d_sigma_s8_d_lns": np.asarray(
                    md["d_sigma_s8_d_lns"], dtype=np.float64
                ),
                "F_data_fid": np.asarray(md["F_data_fid"], dtype=np.float64),
                "dF_d_lns": np.asarray(md["dF_d_lns"], dtype=np.float64),
                "H_F_lns": np.asarray(md["H_F_lns"], dtype=np.float64),
                "P_other_diag": np.asarray(md["P_other_diag"], dtype=np.float64),
                "d_s8_dtheta": np.asarray(md["d_s8_dtheta"], dtype=np.float64),
                "max_rel_err_in_validity_box": float(md["max_rel_err_in_validity_box"]),
            }

    def predict(
        self,
        n_eff: Sequence[float] | np.ndarray,
        sigma_gamma: Sequence[float] | np.ndarray,
        m_prior: float | Sequence[float] | np.ndarray = 0.01,
        delta_m: Sequence[float] | np.ndarray | None = None,
        *,
        mode: str = "3x2pt",
        ref_n_eff: Sequence[float] | np.ndarray | None = None,
        ref_sigma_gamma: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Map per-bin ``(n_eff, sigma_gamma, m_prior, delta_m)`` to ``(sigma(S8), Delta S8)``.

        Parameters
        ----------
        n_eff : array-like of shape (4,)
            Per-bin effective galaxy density (gal/arcmin^2) when ``ref_n_eff`` is
            omitted, or raw scorer ``n_eff`` counts when paired with ``ref_n_eff``
            and ``ref_sigma_gamma`` from the release baseline on the same tiles.
        sigma_gamma : array-like of shape (4,)
            Per-bin calibrated per-component shear dispersion ``sigma_e / R_total``.
        m_prior : float or array-like of shape (4,)
            Per-bin Gaussian prior width on multiplicative bias ``m_i``.
        delta_m : array-like of shape (4,), optional
            Per-bin residual multiplicative shear bias ``Delta m_i``.
        mode : {"3x2pt", "shear"}
            UNIONS harmonic 3x2pt (default) or cosmic-shear-only (``LL``).
        """
        if mode not in self._modes:
            raise ValueError(f"Unknown mode {mode!r}; use {sorted(self._modes)}")
        md = self._modes[mode]

        ne = _as_vec4(n_eff, "n_eff")
        sg = _as_vec4(sigma_gamma, "sigma_gamma")
        mp = _as_vec4(m_prior, "m_prior")
        if np.any(ne <= 0) or np.any(sg <= 0) or np.any(mp <= 0):
            raise ValueError(
                "n_eff, sigma_gamma, and m_prior must all be strictly positive"
            )

        if ref_n_eff is not None or ref_sigma_gamma is not None:
            if ref_n_eff is None or ref_sigma_gamma is None:
                raise ValueError("Pass both ref_n_eff and ref_sigma_gamma, or neither")
            ne_ref = _as_vec4(ref_n_eff, "ref_n_eff")
            sg_ref = _as_vec4(ref_sigma_gamma, "ref_sigma_gamma")
        else:
            ne_ref = np.asarray(self.fiducial_survey["n_eff_arcmin2"], dtype=np.float64)
            sg_ref = np.asarray(self.fiducial_survey["sigma_gamma"], dtype=np.float64)

        # Shape-noise power scaling factor s_i = (sg_i^2 / ne_i) / (sg_ref_i^2 / ne_ref_i).
        s = (sg * sg / ne) / (sg_ref * sg_ref / ne_ref)
        lns = np.log(s)

        F_data = (
            md["F_data_fid"]
            + np.einsum("i,ijk->jk", lns, md["dF_d_lns"])
            + 0.5 * np.einsum("i,j,ijkl->kl", lns, lns, md["H_F_lns"])
        )
        F_data = 0.5 * (F_data + F_data.T)
        prior_diag = md["P_other_diag"].copy()
        for bi, mi in enumerate(md["m_param_indices"]):
            prior_diag[mi] = 1.0 / (mp[bi] * mp[bi])
        F_tot = F_data + np.diag(prior_diag)
        cov_theta = np.linalg.inv(F_tot)
        d_s8 = md["d_s8_dtheta"]
        var_s8 = float(d_s8 @ cov_theta @ d_s8)
        if var_s8 <= 0.0:
            raise RuntimeError(
                f"Fisher matrix left positive-definite regime at noise_scale_s={s.tolist()}"
            )
        sigma_s8 = float(np.sqrt(var_s8))
        sigma_fid = md["fiducial_sigma_s8"]

        dm = (
            np.zeros(4, dtype=np.float64)
            if delta_m is None
            else _as_vec4(delta_m, "delta_m")
        )
        delta_s8 = float(md["dS8_dm"] @ dm)

        vr = self.validity_range
        warnings: list[str] = []
        if np.any(s < vr["noise_scale_s_min"]) or np.any(s > vr["noise_scale_s_max"]):
            warnings.append(
                f"noise_scale_s={np.round(s, 3).tolist()} outside [{vr['noise_scale_s_min']}, {vr['noise_scale_s_max']}]"
            )
        if np.any(mp < vr["m_prior_min"]) or np.any(mp > vr["m_prior_max"]):
            warnings.append(
                f"m_prior={mp.tolist()} outside [{vr['m_prior_min']}, {vr['m_prior_max']}]"
            )
        if np.any(np.abs(dm) > vr["abs_delta_m_max"]):
            warnings.append(
                f"|delta_m|={np.round(np.abs(dm), 4).tolist()} exceeds {vr['abs_delta_m_max']}"
            )

        return {
            "mode": mode,
            "sigma_s8": sigma_s8,
            "sigma_s8_fiducial": sigma_fid,
            "delta_sigma_s8_pct": float((sigma_s8 / sigma_fid - 1.0) * 100.0),
            "delta_s8": delta_s8,
            "delta_s8_sigma": float(delta_s8 / sigma_s8),
            "noise_scale_s": s.tolist(),
            "info_gain_per_bin": (1.0 / s).tolist(),
            "m_prior": mp.tolist(),
            "delta_m": dm.tolist(),
            "in_validity_range": len(warnings) == 0,
            "validity_warnings": warnings,
        }

    def from_scorer(
        self,
        result: dict[str, Any],
        release_result: dict[str, Any],
        *,
        m_prior: float | Sequence[float] | np.ndarray = 0.01,
        delta_m: Sequence[float] | np.ndarray | None = None,
        mode: str = "3x2pt",
    ) -> dict[str, Any]:
        """Predict ``(sigma(S8), Delta S8)`` directly from two ``score_candidate`` dicts."""
        ne = [result["bins"][b]["n_eff"] for b in Z_BIN_NAMES]
        sg = [result["bins"][b]["sigma_gamma"] for b in Z_BIN_NAMES]
        ne_ref = [release_result["bins"][b]["n_eff"] for b in Z_BIN_NAMES]
        sg_ref = [release_result["bins"][b]["sigma_gamma"] for b in Z_BIN_NAMES]
        return self.predict(
            ne,
            sg,
            m_prior=m_prior,
            delta_m=delta_m,
            mode=mode,
            ref_n_eff=ne_ref,
            ref_sigma_gamma=sg_ref,
        )


_DEFAULT_MAP: S8ResponseMap | None = None


def _get_default_map() -> S8ResponseMap:
    global _DEFAULT_MAP
    if _DEFAULT_MAP is None:
        _DEFAULT_MAP = S8ResponseMap()
    return _DEFAULT_MAP


def predict_s8(
    n_eff: Sequence[float] | np.ndarray,
    sigma_gamma: Sequence[float] | np.ndarray,
    m_prior: float | Sequence[float] | np.ndarray = 0.01,
    delta_m: Sequence[float] | np.ndarray | None = None,
    *,
    mode: str = "3x2pt",
    ref_n_eff: Sequence[float] | np.ndarray | None = None,
    ref_sigma_gamma: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Convenience wrapper around :meth:`S8ResponseMap.predict`."""
    return _get_default_map().predict(
        n_eff,
        sigma_gamma,
        m_prior=m_prior,
        delta_m=delta_m,
        mode=mode,
        ref_n_eff=ref_n_eff,
        ref_sigma_gamma=ref_sigma_gamma,
    )


def predict_s8_from_scorer(
    result: dict[str, Any],
    release_result: dict[str, Any],
    *,
    m_prior: float | Sequence[float] | np.ndarray = 0.01,
    delta_m: Sequence[float] | np.ndarray | None = None,
    mode: str = "3x2pt",
) -> dict[str, Any]:
    """Convenience wrapper around :meth:`S8ResponseMap.from_scorer`."""
    return _get_default_map().from_scorer(
        result, release_result, m_prior=m_prior, delta_m=delta_m, mode=mode
    )
