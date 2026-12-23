"""Star moments of a few exposures under drawn observing conditions, with known truth.

:func:`draw_star_moments` takes a JAX PRNG key, draws conditions that cover what UNIONS sees with
MegaCam in r (seeing, airmass, wind, outer scale, optical state, cadence, star density and S/N), and
simulates every star's moments with :func:`~narcissus.images.psf.physical.simulate_star_moments`:
optics, chip heights, tilts and flatness, a drifting instrument, GalSim phase screens, a fresh field
in each exposure, and guiding jitter, each with its default amplitude.
`validation/validate_psf_sky_floor.py` compares the result with 5.4 million real stars.

Not differentiable: photon-shooting GalSim simulation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jaxtyping import PRNGKeyArray
import numpy as np

from .physical import (
    AtmosphereConfig,
    OpticsConfig,
    ccd_pathologies_from_latents,
    chip_flatness_from_latents,
    draw_psf_latents,
    megacam_layout,
    simulate_star_moments,
)

__all__ = ["draw_star_moments", "slice_trace"]


def slice_trace(trace: Mapping[str, Any], sel: np.ndarray) -> dict[str, Any]:
    """Subset every per-star entry of a `simulate_star_moments` trace to indices or a boolean mask."""
    n_stars = len(trace["exp_idx"])
    return {
        key: val[sel] if isinstance(val, np.ndarray) and len(val) == n_stars else val
        for key, val in trace.items()
    }


def _exposure_cadence_seconds(n_exp: int, rng: np.random.Generator) -> np.ndarray:
    """Start times of exposures: dithers 2.5 to 4 minutes apart, one gap of 1 to 2 hours in the middle
    (from four exposures on), and the last exposure on the next night (from five on)."""
    times = [0.0]
    for e in range(1, n_exp):
        if e == n_exp - 1 and n_exp >= 5:
            step = float(rng.uniform(22.0, 26.0) * 3600.0)
        elif e == n_exp // 2 and n_exp >= 4:
            step = float(rng.uniform(1.0, 2.0) * 3600.0)
        else:
            step = float(rng.uniform(150.0, 240.0))
        times.append(times[-1] + step)
    return np.asarray(times, dtype=np.float64)


def draw_star_moments(
    key: PRNGKeyArray,
    *,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 18,
    exptime_s: float = 200.0,
    n_photons: int = 40_000,
    stamp_size: int = 37,
    max_screen_size_m: float = 512.0,
) -> dict[str, Any]:
    """Draw UNIONS-like conditions from `key` and simulate the moments of training and held-out stars.

    Returns ``conditions`` (a dict of what was drawn), and ``train`` and ``test``, the
    `simulate_star_moments` traces of the training stars and of the ``test_per_ccd`` held-out stars
    on each chip of each exposure. In both, ``measured`` is the noisy moment ``[T, M1, M2]`` and
    ``total`` the true one.
    """
    import jax

    k_env, k_stars, k_lat = jax.random.split(key, 3)
    env_seed = int(jax.random.randint(k_env, (), 1, 2**31 - 1, dtype=jax.numpy.int32))
    star_seed = int(jax.random.randint(k_stars, (), 1, 2**31 - 1, dtype=jax.numpy.int32))
    rng_env = np.random.default_rng(env_seed)
    rng_stars = np.random.default_rng(star_seed)

    layout, centers_as = megacam_layout(nx_ccd=nx_ccd, ny_ccd=ny_ccd)
    n_ccd = layout.n_ccd

    # Training stars per chip in UNIONS r (80% of all PSF stars): median 64, mean 81.
    train_per_ccd = int(round(np.exp(rng_env.uniform(np.log(55.0), np.log(120.0)))))
    times_s = _exposure_cadence_seconds(int(n_exp), rng_env)
    night_state = tuple(float(v) for v in rng_env.normal(0.0, 0.06, size=3))
    astig_field = float(rng_env.uniform(0.18, 0.32))
    coma_field = float(rng_env.uniform(0.08, 0.16))

    atmospheres = []
    for _ in range(int(n_exp)):
        dimm = float(rng_env.uniform(0.50, 1.05))
        mass = float(rng_env.uniform(0.20, min(0.55, 0.85 * dimm)))
        airmass = float(rng_env.uniform(1.02, 1.55))
        atmospheres.append(
            AtmosphereConfig(
                airmass=airmass,
                alt_deg=float(np.degrees(np.arcsin(1.0 / airmass))),
                dimm_seeing_arcsec=dimm,
                mass_seeing_arcsec=mass,
                wind_speed_mps=float(rng_env.uniform(2.0, 14.0)),
                wind_dir_deg=float(rng_env.uniform(0.0, 360.0)),
                outer_scale_m=float(rng_env.uniform(20.0, 60.0)),
                exptime_s=float(exptime_s),
                screen_scale_m=0.5,
                max_screen_size_m=float(max_screen_size_m),
                kcrit=0.2,
                free_alt_km=(0.5, 2.0, 5.0),
                free_cn2_m13=(0.30, 0.40, 0.30),
                ground_alt_km=(0.05,),
                ground_weights=(1.0,),
            )
        )

    stars_per_ccd = train_per_ccd + int(test_per_ccd)
    n_stars = int(n_exp) * n_ccd * stars_per_ccd
    exp_idx = np.repeat(np.arange(int(n_exp)), n_ccd * stars_per_ccd)
    ccd = np.tile(np.repeat(np.arange(n_ccd), stars_per_ccd), int(n_exp))
    is_test = np.tile(np.arange(stars_per_ccd) >= train_per_ccd, int(n_exp) * n_ccd)
    x_px, y_px = (
        rng_stars.uniform(size=(int(n_exp) * n_ccd, 2, stars_per_ccd)) * np.array(layout.ccd_shape_px)[:, None]
    ).transpose(1, 0, 2).reshape(2, n_stars)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    snr = np.exp(rng_stars.uniform(np.log(35.0), np.log(380.0), size=n_stars))

    latents = draw_psf_latents(k_lat, int(n_exp), n_stars, n_ccd=n_ccd)
    heights, tilts = ccd_pathologies_from_latents(
        latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.08
    )
    flat_amps, flat_phases = chip_flatness_from_latents(latents["flatness"], list(range(n_ccd)))
    trace = simulate_star_moments(
        exp_idx,
        ccd,
        uv[:, 0],
        uv[:, 1],
        snr,
        optics=OpticsConfig(
            astig_field=astig_field,
            coma_field=coma_field,
            night_state=night_state,
            ccd_height=heights,
            ccd_tilt=tilts,
            ccd_centers_arcsec=centers_as,
            ccd_flatness_amp_arcsec2=flat_amps,
            ccd_flatness_phase=flat_phases,
        ),
        atmosphere=atmospheres,
        latents=latents,
        n_photons=int(n_photons),
        stamp_size=int(stamp_size),
        include_drift=True,
        include_fresh_spatial=True,
        exposure_times_s=times_s,
    )
    return {
        "conditions": {
            "train_per_ccd": train_per_ccd,
            "exposure_times_s": times_s,
            "dimm_seeing_arcsec": [a.dimm_seeing_arcsec for a in atmospheres],
            "airmass": [a.airmass for a in atmospheres],
            "wind_speed_mps": [a.wind_speed_mps for a in atmospheres],
            "wind_dir_deg": [a.wind_dir_deg for a in atmospheres],
        },
        "train": slice_trace(trace, ~is_test),
        "test": slice_trace(trace, is_test),
    }
