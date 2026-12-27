"""The ellipticity of a sheared galaxy."""

from __future__ import annotations

from typing import Literal

__all__ = ["Composition", "compose_ellipticity"]

Composition = Literal["seitz_schneider", "linear"]


def compose_ellipticity(e1, e2, g1, g2, *, composition: Composition = "seitz_schneider"):
    """Ellipticity `(e1, e2)` of a galaxy after a reduced shear `(g1, g2)`, for NumPy or JAX arrays.

    Ellipticities are `(a - b) / (a + b)`. `"seitz_schneider"` is exact,
    `(e + g) / (1 + conj(g) * e)`; `"linear"` is `e + g`.
    """
    if composition == "linear":
        return e1 + g1, e2 + g2
    if composition != "seitz_schneider":
        raise ValueError(f"composition must be 'seitz_schneider' or 'linear', got {composition!r}")
    e, g = e1 + 1j * e2, g1 + 1j * g2
    out = (e + g) / (1.0 + g.conjugate() * e)
    return out.real, out.imag
