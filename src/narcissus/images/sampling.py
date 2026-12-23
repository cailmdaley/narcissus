"""Truth fluxes: AB magnitudes in nanomaggies, the unit of a `TruthCatalog`'s `flux_<band>`."""

import numpy as np


def ab_mag_to_nanomaggies(mag: np.ndarray) -> np.ndarray:
    """Convert AB magnitudes to linear nanomaggies (`m_AB = 22.5 - 2.5 log10 F_nmgy`)."""
    return np.power(10.0, (22.5 - np.asarray(mag, dtype=np.float64)) / 2.5).astype(np.float32)
