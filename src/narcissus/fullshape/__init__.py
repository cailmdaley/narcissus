"""Full shape: three-dimensional galaxy clustering in redshift space.

- `eft`: one-loop power-spectrum and correlation-function multipoles; its functions are also
  available from the package itself.
- `window`: survey window and photometric-redshift smearing.
- `estimators`: power-spectrum and correlation-function estimators.
- `covariance`: analytic covariance of the multipoles.
- `mocks`: redshift-space galaxy mocks.
- `lensing`: galaxy-galaxy lensing of the same galaxies, and its covariance with the multipoles.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["covariance", "eft", "estimators", "lensing", "mocks", "window"],
    {
        "eft": [
            "EFTLoopTable",
            "EFTParams",
            "ap_parameters",
            "eft_loop_table",
            "eft_multipoles",
            "eft_multipoles_from_cosmology",
            "eft_pk_mu",
            "eft_xi_from_cosmology",
            "eft_xi_multipoles",
            "split_wiggle_nowiggle",
            "xi_to_wp",
        ],
        "window": ["pk_to_xi_multipoles"],
    },
)
