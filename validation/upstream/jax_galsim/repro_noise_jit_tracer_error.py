"""Minimal standalone reproducer for JAX-GalSim PoissonNoise and CCDNoise failing under jax.jit/vmap.

Both `PoissonNoise._applyTo` and `CCDNoise._applyTo` in `jax_galsim/noise.py` compute:

    frac_sky = self.sky_level - image.dtype(self.sky_level)

Because `image.dtype` is a NumPy scalar constructor (`np.float64` / `np.float32`), calling
`image.dtype(self.sky_level)` on a JAX tracer invokes `__array__()` and raises
`jax.errors.TracerArrayConversionError` whenever `sky_level` is traced under `jax.jit`
or `jax.vmap`. Replacing `image.dtype(self.sky_level)` with `jnp.asarray(self.sky_level, dtype=image.dtype)`
fixes both classes.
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

    def add_poisson(sky):
        im = jgs.Image(jnp.full((8, 8), 10.0, dtype=jnp.float64), scale=0.2)
        im.addNoise(jgs.PoissonNoise(rng=jgs.BaseDeviate(123), sky_level=sky))
        return im.array

    def add_ccd(sky):
        im = jgs.Image(jnp.full((8, 8), 10.0, dtype=jnp.float64), scale=0.2)
        im.addNoise(jgs.CCDNoise(rng=jgs.BaseDeviate(123), sky_level=sky, gain=1.0, read_noise=5.0))
        return im.array

    for name, fn in (("PoissonNoise", add_poisson), ("CCDNoise", add_ccd)):
        # Eager works
        out_eager = fn(jnp.float64(100.0))
        print(f"{name} eager: OK (mean={float(jnp.mean(out_eager)):.3f})")

        # jit fails
        try:
            jax.jit(fn)(jnp.float64(100.0))
            print(f"{name} jit:   OK")
        except Exception as exc:
            first_line = str(exc).splitlines()[0]
            print(f"{name} jit:   RAISES {type(exc).__name__}: {first_line}")

        # vmap fails
        try:
            jax.vmap(fn)(jnp.array([50.0, 100.0, 200.0]))
            print(f"{name} vmap:  OK")
        except Exception as exc:
            first_line = str(exc).splitlines()[0]
            print(f"{name} vmap:  RAISES {type(exc).__name__}: {first_line}")


if __name__ == "__main__":
    main()
