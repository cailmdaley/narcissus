"""Deployable pure-NumPy continuous conditional radial score estimator for UNIONS.

Provides the winning Track A Rung 5 estimator as a lightweight, dependency-free
NumPy function of real ShapePipe v2.1.0-rc.2 metacalibration catalogue columns
(zero JAX, scikit-learn, or simulation-truth dependencies).

Two variants are packaged under ``models/``:
- ``"ngmix_branch"`` (7 per-branch ngmix spin-0 columns): +2.87 ± 0.15% shear
  information over 12-cell ``e_score`` on held-out dark-rc2 test blocks (+3.57%
  on real-sky Balrog), with matched shear bias.
- ``"snr_size"`` (2 columns, ``S/N`` and ``T/T_PSF`` — exact same inputs as
  ``e_score``): +2.51 ± 0.11% shear information over ``e_score`` on dark-rc2
  test (+2.74% on Balrog), capturing 87% of the gain with zero new catalogue
  columns.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..scorer import metacal_select, preselect_mask
from .features import extract_features, required_columns_for

MODELS_DIR = Path(__file__).with_name("models")
DEPLOYABLE_VARIANTS: dict[str, str] = {
    "ngmix_branch": "score_ngmix_branch.npz",
    "snr_size": "score_snr_size.npz",
}


def _hat_weights(r: np.ndarray, knots: np.ndarray) -> np.ndarray:
    k = len(knots)
    rc = np.clip(r, knots[0], knots[-1] - 1e-6)
    j = np.clip(np.searchsorted(knots, rc, side="right") - 1, 0, k - 2)
    t = (rc - knots[j]) / (knots[j + 1] - knots[j])
    out = np.zeros((r.size, k), dtype=np.float64)
    idx = np.arange(r.size)
    out[idx, j.ravel()] = 1.0 - t.ravel()
    out[idx, j.ravel() + 1] = t.ravel()
    return out.reshape(r.shape + (k,))


@dataclass(frozen=True)
class ContinuousScoreEstimator:
    """Pure-NumPy continuous conditional radial score estimator ``psi(e, x) = e * W(|e|, x)``."""

    variant: str
    feature_set: str
    mean: np.ndarray
    scale: np.ndarray
    knots: np.ndarray
    r_norm: float
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    @classmethod
    def load(cls, variant: str = "ngmix_branch") -> ContinuousScoreEstimator:
        if variant not in DEPLOYABLE_VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}; choose from {sorted(DEPLOYABLE_VARIANTS)}"
            )
        path = MODELS_DIR / DEPLOYABLE_VARIANTS[variant]
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        layers = tuple(
            (data[f"w_{i}"].astype(np.float64), data[f"b_{i}"].astype(np.float64))
            for i in range(meta["n_layers"])
        )
        return cls(
            variant=variant,
            feature_set=meta["feature_set"],
            mean=data["mean"].astype(np.float64),
            scale=data["scale"].astype(np.float64),
            knots=data["knots"].astype(np.float64),
            r_norm=float(meta["r_norm"]),
            layers=layers,
        )

    def radial_weight(self, r: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Evaluate scalar radial score weight ``W(|e|, x)``."""
        u = (np.asarray(features, dtype=np.float64) - self.mean) / self.scale
        h = u
        for w, b in self.layers[:-1]:
            z = h @ w + b
            h = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        w_last, b_last = self.layers[-1]
        a = h @ w_last + b_last
        phi = _hat_weights(np.asarray(r, dtype=np.float64), self.knots)
        return np.sum(a * phi, axis=-1) / max(self.r_norm, 1e-6)

    def __call__(
        self,
        obs: Mapping[str, np.ndarray],
        *,
        sky_mask: str = "mask4",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(w, e_hat)`` for one metacalibration branch (``BranchObs`` view)."""
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        n = len(sel)
        w = np.zeros(n, dtype=np.float64)
        e_hat = np.zeros((2, n), dtype=np.float64)
        if np.any(sel):
            g1 = np.asarray(obs["g1"][sel], dtype=np.float64)
            g2 = np.asarray(obs["g2"][sel], dtype=np.float64)
            x = extract_features(obs, self.feature_set, mask=sel)
            rad_w = self.radial_weight(np.hypot(g1, g2), x)
            w[sel] = 1.0
            e_hat[0, sel] = g1 * rad_w
            e_hat[1, sel] = g2 * rad_w
        return w, e_hat

    @property
    def required_columns(self) -> tuple[str, ...]:
        return required_columns_for(self.feature_set)


def make_deployable_score_candidate(
    variant: str = "ngmix_branch", *, sky_mask: str = "mask4"
):
    """Return a referee-compatible callable for a packaged winning Rung 5 estimator."""
    est = ContinuousScoreEstimator.load(variant)

    def candidate(obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return est(obs, sky_mask=sky_mask)

    candidate.name = f"deploy_score_{variant}"  # type: ignore[attr-defined]
    candidate.required_columns = est.required_columns  # type: ignore[attr-defined]
    candidate.params = {"variant": variant, "r_norm": est.r_norm, "sky_mask": sky_mask}  # type: ignore[attr-defined]
    return candidate
