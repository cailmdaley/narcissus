"""Check `narcissus.redshift.som` against two independent codes.

  1. Training, assignment and grouping with the Euclidean distance against
     `sp_validation.nz.calibration`, from the same starting map.
  2. Assignment with the noise-aware asinh distance against DES's `NoiseSOM.py`
     (`AndresaCampos/sompz_y6`).

Both are read from checkouts under `$REDSHIFT_REF_ROOT`; `NoiseSOM.py` imports pandas.
Writes `validation/results/som_validation.json`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.redshift.som import SOM, assign_som, group_som_cells, train_som

REF_ROOT = Path(os.environ.get("REDSHIFT_REF_ROOT", "/scratch/cdaley/redshift-scope-repos"))
OUT = Path(__file__).resolve().parent / "results" / "som_validation.json"


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ugriz(rng, n: int) -> np.ndarray:
    """Magnitudes of `n` galaxies driven by redshift and spectral type."""
    z, sed = rng.uniform(0.08, 1.35, size=n), rng.normal(size=n)
    zero, slope_z = np.array([22.0, 21.2, 20.6, 20.1, 19.8]), np.array([1.8, 1.4, 1.1, 0.8, 0.6])
    slope_sed, noise = np.array([0.6, 0.3, 0.0, -0.2, -0.35]), np.array([0.12, 0.08, 0.06, 0.06, 0.08])
    return zero + z[:, None] * slope_z + sed[:, None] * slope_sed + rng.normal(size=(n, 5)) * noise


def against_sp_validation() -> dict:
    ref = load_module(REF_ROOT / "sp_validation" / "src" / "sp_validation" / "nz" / "calibration.py")
    rng = np.random.default_rng(101)
    mag_train, mag = ugriz(rng, 3000), ugriz(rng, 20000)
    side, epochs, n_groups = 15, 30, 40

    # The starting map of `ref.train`: a plane along the first two principal components, plus jitter
    x = ref.features(mag_train)
    x_std = (x - x.mean(0)) / x.std(0)
    _, s, v = np.linalg.svd(x_std, full_matrices=False)
    grid = np.stack(np.meshgrid(np.linspace(-2, 2, side), np.linspace(-2, 2, side)), axis=-1).reshape(-1, 2)
    init = grid @ (v[:2] * s[:2, None] / np.sqrt(len(x_std)))
    init = init + np.random.default_rng(42).normal(0, 0.001, init.shape)

    model = ref.train(mag_train, side=side, epochs=epochs, seed=42)
    som = train_som(x, (side, side), epochs=epochs, init=init)
    dist_ref, cell_ref = ref.assign(mag, model)
    cell, dsq = assign_som(som, ref.features(mag))
    return {
        "code_max_abs_diff": float(np.max(np.abs(np.asarray(som.code) - model["code"]))),
        "cell_match_fraction": float(np.mean(np.asarray(cell) == cell_ref)),
        "distance_max_abs_diff": float(np.max(np.abs(np.sqrt(np.asarray(dsq)) - dist_ref))),
        "group_match_fraction": float(np.mean(group_som_cells(som, n_groups) == ref.group_cells(model, n_groups))),
    }


def against_sompz_y6() -> dict:
    ref = load_module(REF_ROOT / "sompz_y6" / "sompz" / "NoiseSOM.py")
    rng = np.random.default_rng(202)
    n_cells, n_bands, n_obj = 16 * 16, 4, 500
    cells = np.exp(rng.uniform(1.0, 6.0, size=(n_cells, n_bands)))
    flux = np.exp(rng.uniform(1.0, 6.0, size=(n_obj, n_bands)))
    err = 0.05 * flux + 1.5
    flux[:20, 0] = rng.uniform(-5.0, -0.1, size=20)  # negative fluxes
    flux[20:30, 2], err[20:30, 2] = 2000.0, 1.0  # very high S/N

    dsq_ref = ref.AsinhMetric(lnScaleSigma=0.4, lnScaleStep=0.02, maxSigma=3.0)(cells, flux, err).T
    som = SOM(code=jnp.asarray(cells), shape=(16, 16), center=jnp.zeros(n_bands), scale=jnp.ones(n_bands), metric="asinh",
              min_error=0.0)  # DES's `AsinhMetric` has no floor
    cell, dsq = assign_som(som, flux, errors=err, batch_size=64)
    return {
        "cell_match_fraction": float(np.mean(np.asarray(cell) == np.argmin(dsq_ref, axis=1))),
        "dsq_max_rel_diff": float(np.max(np.abs(np.asarray(dsq) / dsq_ref.min(axis=1) - 1.0))),
    }


def main():
    result = {"sp_validation": against_sp_validation(), "sompz_y6": against_sompz_y6()}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
