"""Minimal standalone reproducer for JAX-GalSim Moffat silent wrong gradient wrt beta.

`jax_galsim.Moffat` documents that it does not support autodiff with respect to `beta`
for Fourier-space evaluations, and places `jax.lax.stop_gradient(self.beta)` in
`_kValue` and `_kValue_untrunc_interp_coeffs` (PR #199). However, `self.beta` still
enters `scale_radius` (when constructed via `fwhm` or `half_light_radius`),
`_knorm_bis` (`2**beta * Gamma(beta - 1)`), and `_maxk` WITHOUT `stop_gradient`.

Calling `jax.grad` with respect to `beta` therefore neither raises an error nor
returns zero: it silently returns a wrong partial derivative (wrong sign and ~21.6x
relative error for `fwhm=0.7`, and wrong by ~110% even when `scale_radius` is fixed).
"""

from __future__ import annotations

import importlib.metadata

import galsim
import galsim.errors

if not hasattr(galsim.errors, "GalSimFFTSizeWarning"):
    class _GalSimFFTSizeWarning(galsim.errors.GalSimWarning):
        pass
    galsim.errors.GalSimFFTSizeWarning = _GalSimFFTSizeWarning

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax_galsim as jgs


def main() -> None:
    print(
        f"jax={jax.__version__} galsim={galsim.__version__} "
        f"JAX-GalSim={importlib.metadata.version('JAX-GalSim')}"
    )
    gs = jgs.GSParams(minimum_fft_size=128, maximum_fft_size=128)
    beta0 = jnp.float64(3.5)
    eps = 1e-5

    # Case 1: Moffat parameterized by fwhm (scale_radius depends on beta)
    def loss_fwhm(beta):
        im = jgs.Moffat(beta=beta, fwhm=0.7, flux=1.0, gsparams=gs).drawImage(
            nx=32, ny=32, scale=0.187, method="fft", dtype=jnp.float64
        ).array
        return jnp.sum(im ** 2)

    g_ad = float(jax.jit(jax.grad(loss_fwhm))(beta0))
    g_fd = float((loss_fwhm(beta0 + eps) - loss_fwhm(beta0 - eps)) / (2.0 * eps))
    print(f"Moffat(fwhm=0.7)         dL/dbeta: jax.grad={g_ad:+.6e}  FD={g_fd:+.6e}  rel_err={abs(g_ad - g_fd) / abs(g_fd):.3f}")

    # Case 2: Moffat parameterized by scale_radius (beta still leaks through _knorm_bis & _maxk)
    def loss_r0(beta):
        im = jgs.Moffat(beta=beta, scale_radius=0.5, flux=1.0, gsparams=gs).drawImage(
            nx=32, ny=32, scale=0.187, method="fft", dtype=jnp.float64
        ).array
        return jnp.sum(im ** 2)

    g_ad2 = float(jax.jit(jax.grad(loss_r0))(beta0))
    g_fd2 = float((loss_r0(beta0 + eps) - loss_r0(beta0 - eps)) / (2.0 * eps))
    print(f"Moffat(scale_radius=0.5) dL/dbeta: jax.grad={g_ad2:+.6e}  FD={g_fd2:+.6e}  rel_err={abs(g_ad2 - g_fd2) / abs(g_fd2):.3f}")

    # Case 3: Moffat jacfwd wrt fwhm fails (custom_vjp without JVP)
    def loss_fwhm_param(fwhm):
        im = jgs.Moffat(beta=3.5, fwhm=fwhm, flux=1.0, gsparams=gs).drawImage(
            nx=32, ny=32, scale=0.187, method="fft", dtype=jnp.float64
        ).array
        return jnp.sum(im ** 2)

    try:
        jf = float(jax.jit(jax.jacfwd(loss_fwhm_param))(jnp.float64(0.7)))
        print(f"Moffat jacfwd(fwhm): OK ({jf:+.6e})")
    except Exception as exc:
        print(f"Moffat jacfwd(fwhm): RAISES {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
