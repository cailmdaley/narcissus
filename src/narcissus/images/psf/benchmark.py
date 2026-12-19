"""PSF model benchmark harness: CRN difficulty ladder, error bars, paired differences, and held-out pathologies.

Provides :func:`benchmark`, a single-call evaluator taking
``fit_predict(train_stars, test_positions) -> model_moments`` and a JAX PRNG key.
Every key draws fresh observing conditions (seeing, airmass, wind speed and direction,
outer scale, optical state, and star density) covering the UNIONS MegaCam range, simulates
true star moments with GalSim phase screens (distinct from any fitted model's prior), and
evaluates over ``n_keys`` independent keys to return means, standard errors, and paired
differences against an optional ``baseline`` model on the exact same conditions and stars.

Across the six progressive levels in ``BENCHMARK_LEVELS``, every key uses common random
numbers (identical observing conditions, identical test stars, and nested training stars),
adding one physical component per level so level-to-level changes isolate that component.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any

from jaxtyping import PRNGKeyArray
import numpy as np

from .physical import (
    DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    AtmosphereConfig,
    ChromaticConfig,
    DriftConfig,
    FreshSpatialConfig,
    OpticsConfig,
    SiteConfig,
    StarContaminationConfig,
    binary_moments_from_latents,
    ccd_pathologies_from_latents,
    chip_flatness_from_latents,
    draw_psf_latents,
    megacam_layout,
    simulate_star_moments,
)
from .scoring import closure, slice_trace

__all__ = [
    "BENCHMARK_LEVELS",
    "DEFAULT_N_KEYS",
    "HELDOUT_LEVEL",
    "benchmark",
    "evaluate_benchmark_case",
    "generate_benchmark_case",
    "generate_benchmark_ladder_cases",
    "paired_difference",
    "summarize_evaluations",
]

BENCHMARK_LEVELS: tuple[str, ...] = (
    "optics",
    "atmosphere",
    "jitter",
    "chip_edges",
    "drift",
    "sparse_binaries",
)
# @sc [decision:images_and_psf.psf_model]
HELDOUT_LEVEL: str = "heldout"
# Chosen from the N=10 CRN ladder so paired SE(fp6+gp8 - poly_ccd) < 10% of the headline
# additive-shear gap on every level (N=7 optics, 25 atmosphere/sparse_binaries, 37-42
# heldout/chip_edges/jitter, 62 drift).
# @sc [decision:images_and_psf.psf_model]
DEFAULT_N_KEYS: int = 64

_DEV_SEED_SALT: int = 0x1A2B3C4D
_HELDOUT_SEED_SALT: int = 0x5E6F7081

_TRAIN_PUBLIC_KEYS: tuple[str, ...] = (
    "exp_idx",
    "ccd",
    "u_arcmin",
    "v_arcmin",
    "snr",
    "gi_color",
    "measured",
    "exposure_times_s",
    "ccd_centers_arcmin",
)
_TEST_PUBLIC_KEYS: tuple[str, ...] = (
    "exp_idx",
    "ccd",
    "u_arcmin",
    "v_arcmin",
    "snr",
    "gi_color",
    "exposure_times_s",
    "ccd_centers_arcmin",
)


def _level_flags(level: str) -> dict[str, bool]:
    if level == HELDOUT_LEVEL:
        return {
            "include_optics": True,
            "include_atmosphere": True,
            "include_jitter": True,
            "include_ccd": True,
            "include_chip_flatness": True,
            "include_drift": True,
            "sparse": True,
            "include_binaries": True,
            "include_brighter_fatter": True,
            "include_chromatic": True,
            "include_fresh_spatial": True,
            "sub_unity_seeing": True,
        }
    if level not in BENCHMARK_LEVELS:
        valid = ", ".join((*BENCHMARK_LEVELS, HELDOUT_LEVEL))
        raise ValueError(f"Unknown benchmark level {level!r}; expected one of: {valid}")
    rank = BENCHMARK_LEVELS.index(level)
    return {
        "include_optics": True,
        "include_atmosphere": rank >= 1,
        "include_jitter": rank >= 2,
        "include_ccd": rank >= 3,
        "include_chip_flatness": rank >= 3,
        "include_drift": rank >= 4,
        "sparse": rank >= 5,
        "include_binaries": rank >= 5,
        "include_brighter_fatter": False,
        "include_chromatic": False,
        "include_fresh_spatial": rank >= 1,
        "sub_unity_seeing": False,
    }


def _exposure_cadence_seconds(n_exp: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic multi-timescale observing cadence covering ~3 min, ~1.5 h, and next night."""
    if n_exp <= 1:
        return np.zeros(n_exp, dtype=np.float64)
    times = [0.0]
    for e in range(1, n_exp):
        if e == n_exp - 1 and n_exp >= 5:
            # Next-night exposure (+22 to +26 h) probing ~0.20 temporal correlation.
            step = float(rng.uniform(22.0, 26.0) * 3600.0)
        elif e == n_exp // 2 and n_exp >= 4:
            # 1–2 h gap probing ~0.40 temporal correlation.
            step = float(rng.uniform(1.0, 2.0) * 3600.0)
        else:
            # Consecutive dithered exposure (2.5–4.0 min) probing 0.71–0.80 correlation.
            step = float(rng.uniform(150.0, 240.0))
        times.append(times[-1] + step)
    return np.asarray(times, dtype=np.float64)


def _draw_common_scenario(
    key: PRNGKeyArray,
    *,
    use_heldout_family: bool,
    n_exp: int,
    nx_ccd: int,
    ny_ccd: int,
    test_per_ccd: int,
    exptime_s: float,
    screen_scale_m: float,
    max_screen_size_m: float,
    kcrit: float | None,
) -> dict[str, Any]:
    """Draw level-independent observing conditions, full star pool, and latents for CRN."""
    import jax

    salt = _HELDOUT_SEED_SALT if use_heldout_family else _DEV_SEED_SALT
    root_key = jax.random.fold_in(key, salt)
    k_env, k_stars, k_lat = jax.random.split(root_key, 3)

    env_seed = int(jax.random.randint(k_env, (), 1, 2**31 - 1, dtype=jax.numpy.int32))
    star_seed = int(jax.random.randint(k_stars, (), 1, 2**31 - 1, dtype=jax.numpy.int32))
    rng_env = np.random.default_rng(env_seed)
    rng_stars = np.random.default_rng(star_seed)

    layout, centers_as = megacam_layout(nx_ccd=nx_ccd, ny_ccd=ny_ccd)
    n_ccd = layout.n_ccd

    # UNIONS MegaCam r-band training-star counts (80% of all PSF stars; across 47 v2.1.0 patches,
    # mean 81/CCD, median 64/CCD, sparse quartile <=48/CCD) and S/N distribution (5th-95th [35, 416]).
    train_dense_per_ccd = int(round(np.exp(rng_env.uniform(np.log(55.0), np.log(120.0)))))
    train_sparse_per_ccd = int(round(np.exp(rng_env.uniform(np.log(24.0), np.log(48.0)))))
    times_s = _exposure_cadence_seconds(int(n_exp), rng_env)

    # Randomised UNIONS-covering optical baseline.
    night_state = tuple(float(v) for v in rng_env.normal(0.0, 0.06, size=3))
    astig_field = float(rng_env.uniform(0.18, 0.32))
    coma_field = float(rng_env.uniform(0.08, 0.16))

    # Per-exposure randomised atmospheric conditions spanning UNIONS Maunakea weather.
    atms: list[AtmosphereConfig] = []
    seeing_list, airmass_list, wind_speed_list, wind_dir_list = [], [], [], []
    for _ in range(int(n_exp)):
        dimm = float(rng_env.uniform(0.50, 1.05))
        mass = float(rng_env.uniform(0.20, min(0.55, 0.85 * dimm)))
        airmass = float(rng_env.uniform(1.02, 1.55))
        alt_deg = float(np.degrees(np.arcsin(1.0 / airmass)))
        wind_spd = float(rng_env.uniform(2.0, 14.0))
        wind_dir = float(rng_env.uniform(0.0, 360.0))
        outer_scale = float(rng_env.uniform(20.0, 60.0))
        seeing_list.append(dimm)
        airmass_list.append(airmass)
        wind_speed_list.append(wind_spd)
        wind_dir_list.append(wind_dir)
        atms.append(
            AtmosphereConfig(
                airmass=airmass,
                alt_deg=alt_deg,
                dimm_seeing_arcsec=dimm,
                mass_seeing_arcsec=mass,
                wind_speed_mps=wind_spd,
                wind_dir_deg=wind_dir,
                outer_scale_m=outer_scale,
                exptime_s=float(exptime_s),
                screen_scale_m=float(screen_scale_m),
                max_screen_size_m=float(max_screen_size_m),
                kcrit=kcrit,
                free_alt_km=(0.5, 2.0, 5.0),
                free_cn2_m13=(0.30, 0.40, 0.30),
                ground_alt_km=(0.05,),
                ground_weights=(1.0,),
            )
        )

    # Full dense star pool; sparse levels take the first `train_sparse_per_ccd` training stars
    # per CCD plus the exact same `test_per_ccd` held-out test stars.
    stars_per_ccd = train_dense_per_ccd + int(test_per_ccd)
    n_stars = int(n_exp) * n_ccd * stars_per_ccd

    exp_list, ccd_list, x_list, y_list, test_list, sparse_keep_list = [], [], [], [], [], []
    for e in range(int(n_exp)):
        for c in range(n_ccd):
            exp_list.append(np.full(stars_per_ccd, e, dtype=np.int64))
            ccd_list.append(np.full(stars_per_ccd, c, dtype=np.int64))
            x_list.append(rng_stars.uniform(0.0, layout.ccd_shape_px[0], size=stars_per_ccd))
            y_list.append(rng_stars.uniform(0.0, layout.ccd_shape_px[1], size=stars_per_ccd))
            is_te = np.zeros(stars_per_ccd, dtype=bool)
            is_te[train_dense_per_ccd:] = True
            test_list.append(is_te)
            keep_sp = np.zeros(stars_per_ccd, dtype=bool)
            keep_sp[:train_sparse_per_ccd] = True
            keep_sp[train_dense_per_ccd:] = True
            sparse_keep_list.append(keep_sp)

    exp_idx = np.concatenate(exp_list)
    ccd = np.concatenate(ccd_list)
    x_px = np.concatenate(x_list)
    y_px = np.concatenate(y_list)
    is_test = np.concatenate(test_list)
    sparse_keep = np.concatenate(sparse_keep_list)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    star_ids = np.arange(n_stars, dtype=np.int64)

    snr = np.exp(rng_stars.uniform(np.log(35.0), np.log(380.0), size=n_stars))
    gi_star = np.clip(rng_stars.normal(1.15, 0.35, size=n_stars), 0.1, 2.4)
    gi_gal = np.clip(rng_stars.normal(0.55, 0.45, size=n_stars), -0.3, 2.2)

    latents = draw_psf_latents(k_lat, int(n_exp), n_stars, n_ccd=n_ccd)

    return {
        "use_heldout_family": use_heldout_family,
        "layout": layout,
        "centers_as": centers_as,
        "n_exp": int(n_exp),
        "n_ccd": n_ccd,
        "train_dense_per_ccd": train_dense_per_ccd,
        "train_sparse_per_ccd": train_sparse_per_ccd,
        "test_per_ccd": int(test_per_ccd),
        "exptime_s": float(exptime_s),
        "times_s": times_s,
        "night_state": night_state,
        "astig_field": astig_field,
        "coma_field": coma_field,
        "atms": atms,
        "seeing_list": seeing_list,
        "airmass_list": airmass_list,
        "wind_speed_list": wind_speed_list,
        "wind_dir_list": wind_dir_list,
        "exp_idx": exp_idx,
        "ccd": ccd,
        "uv": uv,
        "is_test": is_test,
        "sparse_keep": sparse_keep,
        "star_ids": star_ids,
        "snr": snr,
        "gi_star": gi_star,
        "gi_gal": gi_gal,
        "latents": latents,
    }


def _pack_case(
    level: str,
    flags: Mapping[str, bool],
    scenario: Mapping[str, Any],
    trace: Mapping[str, Any],
    is_test: np.ndarray,
    train_per_ccd: int,
) -> dict[str, Any]:
    layout = scenario["layout"]
    n_ccd = int(scenario["n_ccd"])
    uv = scenario["uv"]

    train_truth = slice_trace(trace, ~is_test)
    test_truth = slice_trace(trace, is_test)

    # Public observable dicts passed to fit_predict (no truth leakage).
    train_stars = {k: train_truth[k] for k in _TRAIN_PUBLIC_KEYS if k in train_truth}
    train_stars["ccd_shape_px"] = layout.ccd_shape_px
    test_positions = {k: test_truth[k] for k in _TEST_PUBLIC_KEYS if k in test_truth}
    test_positions["ccd_shape_px"] = layout.ccd_shape_px

    lu = float(uv[:, 0].max() - uv[:, 0].min())
    lv = float(uv[:, 1].max() - uv[:, 1].min())
    area = max(lu * lv, 1e-6)
    train_density = (n_ccd * int(train_per_ccd)) / area

    res = trace["additivity_residual"]
    t_tot = trace["total"][:, 0]
    additivity_rms = {
        "dT_over_T": float(np.sqrt(np.mean((res[:, 0] / t_tot) ** 2))),
        "dM1_over_T": float(np.sqrt(np.mean((res[:, 1] / t_tot) ** 2))),
        "dM2_over_T": float(np.sqrt(np.mean((res[:, 2] / t_tot) ** 2))),
    }

    return {
        "level": level,
        "heldout_seed": bool(scenario["use_heldout_family"]),
        "flags": dict(flags),
        "conditions": {
            "n_exp": int(scenario["n_exp"]),
            "n_ccd": n_ccd,
            "train_per_ccd": int(train_per_ccd),
            "test_per_ccd": int(scenario["test_per_ccd"]),
            "area_arcmin2": area,
            "train_star_density_per_arcmin2": float(train_density),
            "exptime_s": float(scenario["exptime_s"]),
            "dimm_seeing_arcsec": list(scenario["seeing_list"]),
            "airmass": list(scenario["airmass_list"]),
            "wind_speed_mps": list(scenario["wind_speed_list"]),
            "wind_dir_deg": list(scenario["wind_dir_list"]),
            "exposure_times_s": scenario["times_s"].tolist(),
            "median_snr": float(np.median(trace["snr"])),
            "n_binaries_train": int(np.sum(train_truth["is_binary"])),
        },
        "additivity_rms": additivity_rms,
        "train_stars": train_stars,
        "test_positions": test_positions,
        "train_truth": train_truth,
        "test_truth": test_truth,
    }


def _simulate_level_from_scenario(
    scenario: Mapping[str, Any],
    *,
    level: str,
    n_photons: int,
    stamp_size: int,
    cache: dict[str, Any] | None = None,
    drift_trace: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    flags = _level_flags(level)
    latents_full = scenario["latents"]
    centers_as = scenario["centers_as"]
    layout = scenario["layout"]
    n_ccd = int(scenario["n_ccd"])

    if flags["sparse"]:
        sel = scenario["sparse_keep"]
        train_per_ccd = int(scenario["train_sparse_per_ccd"])
    else:
        sel = np.ones(len(scenario["exp_idx"]), dtype=bool)
        train_per_ccd = int(scenario["train_dense_per_ccd"])

    is_test = scenario["is_test"][sel]

    # Exact fast path: `sparse_binaries` is `drift` restricted to `sparse_keep` plus binaries on `measured`.
    if (
        drift_trace is not None
        and level == "sparse_binaries"
        and flags["sparse"]
        and flags["include_binaries"]
    ):
        trace = slice_trace(drift_trace, sel)
        bin_mom, is_bin = binary_moments_from_latents(
            np.asarray(latents_full["binary"], dtype=np.float64)[sel],
            config=StarContaminationConfig(),
        )
        trace["binary_contamination"] = bin_mom
        trace["is_binary"] = is_bin
        trace["measured"] = trace["total"] + trace["noise"] + bin_mom + trace["brighter_fatter"]
        return _pack_case(level, flags, scenario, trace, is_test, train_per_ccd), trace

    heights, tilts = (
        ccd_pathologies_from_latents(
            latents_full["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.08
        )
        if flags["include_ccd"]
        else ({}, {})
    )
    flat_amps, flat_phases = (
        chip_flatness_from_latents(
            latents_full["flatness"], list(range(n_ccd)), amp_arcsec2=DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2
        )
        if flags["include_chip_flatness"]
        else ({}, {})
    )
    optics = OpticsConfig(
        astig_field=float(scenario["astig_field"]),
        coma_field=float(scenario["coma_field"]),
        night_state=tuple(scenario["night_state"]),
        astig_mult_shear=0.008 if flags["sub_unity_seeing"] else 0.0,
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
        ccd_flatness_amp_arcsec2=flat_amps,
        ccd_flatness_phase=flat_phases,
    )

    latents = dict(latents_full)
    latents["noise"] = np.asarray(latents_full["noise"], dtype=np.float64)[sel]
    latents["binary"] = np.asarray(latents_full["binary"], dtype=np.float64)[sel]

    gi_color = np.where(
        is_test & flags["include_chromatic"],
        scenario["gi_gal"][sel],
        scenario["gi_star"][sel],
    )

    # Only pass the per-star component cache when evaluating on the full dense pool.
    use_cache = cache if (cache is not None and not flags["sparse"]) else None
    if use_cache is None and cache is not None and "atm_screens" in cache:
        use_cache = {"atm_screens": cache["atm_screens"], "m_airy": cache["m_airy"]} if "m_airy" in cache else {"atm_screens": cache["atm_screens"]}

    trace = simulate_star_moments(
        scenario["exp_idx"][sel],
        scenario["ccd"][sel],
        scenario["uv"][sel, 0],
        scenario["uv"][sel, 1],
        scenario["snr"][sel],
        optics=optics,
        atmosphere=scenario["atms"],
        latents=latents,
        site=SiteConfig(),
        jitter_sigma_aniso_arcsec=DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
        jitter_sigma_iso_arcsec=DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
        n_photons=int(n_photons),
        stamp_size=int(stamp_size),
        include_atmosphere=flags["include_atmosphere"],
        include_optics=flags["include_optics"],
        include_ccd=flags["include_ccd"],
        include_chip_flatness=flags["include_chip_flatness"],
        include_drift=flags["include_drift"],
        include_fresh_spatial=flags["include_fresh_spatial"],
        include_jitter=flags["include_jitter"],
        include_chromatic=flags["include_chromatic"],
        include_diffusion=True,
        include_dcr=False,
        include_binaries=flags["include_binaries"],
        include_brighter_fatter=flags["include_brighter_fatter"],
        drift_config=DriftConfig(),
        exposure_times_s=scenario["times_s"],
        fresh_spatial_config=FreshSpatialConfig(),
        chromatic_config=ChromaticConfig(),
        gi_color=gi_color,
        contamination_config=StarContaminationConfig(),
        ccd_centers_arcmin=layout.ccd_centers_arcmin,
        star_ids=scenario["star_ids"][sel],
        low_variance_sk=True,
        optics_grid_n=5,
        _cache=use_cache,
    )
    return _pack_case(level, flags, scenario, trace, is_test, train_per_ccd), trace


def generate_benchmark_case(
    key: PRNGKeyArray,
    *,
    level: str = "jitter",
    heldout_seed: bool = False,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 18,
    exptime_s: float = 200.0,
    n_photons: int = 40_000,
    stamp_size: int = 37,
    screen_scale_m: float = 0.5,
    max_screen_size_m: float = 512.0,
    kcrit: float | None = 0.2,
) -> dict[str, Any]:
    """Draw randomised UNIONS-like conditions from `key` and simulate a physical PSF benchmark case.

    For a given `key`, all levels in ``BENCHMARK_LEVELS`` share common random numbers: identical
    observing conditions, identical held-out test stars, and nested training stars. Passing
    ``heldout_seed=True`` or ``level="heldout"`` hashes `key` into a disjoint seed family.
    """
    _level_flags(level)
    use_heldout_family = bool(heldout_seed or level == HELDOUT_LEVEL)
    scenario = _draw_common_scenario(
        key,
        use_heldout_family=use_heldout_family,
        n_exp=n_exp,
        nx_ccd=nx_ccd,
        ny_ccd=ny_ccd,
        test_per_ccd=test_per_ccd,
        exptime_s=exptime_s,
        screen_scale_m=screen_scale_m,
        max_screen_size_m=max_screen_size_m,
        kcrit=kcrit,
    )
    case, _ = _simulate_level_from_scenario(
        scenario, level=level, n_photons=n_photons, stamp_size=stamp_size
    )
    return case


def generate_benchmark_ladder_cases(
    key: PRNGKeyArray,
    *,
    levels: Sequence[str] = (*BENCHMARK_LEVELS, HELDOUT_LEVEL),
    heldout_seed: bool = False,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 18,
    exptime_s: float = 200.0,
    n_photons: int = 40_000,
    stamp_size: int = 37,
    screen_scale_m: float = 0.5,
    max_screen_size_m: float = 512.0,
    kcrit: float | None = 0.2,
) -> dict[str, dict[str, Any]]:
    """Generate a CRN dictionary ``{level: case}`` for one `key`, sharing GalSim screen builds.

    Produces the exact same per-level cases as calling :func:`generate_benchmark_case`
    independently for each level with the same `key`, while reusing built phase screens,
    optical maps, atmospheric moments, and the `drift` trace for `sparse_binaries`.
    """
    level_list = list(levels)
    for lv in level_list:
        _level_flags(lv)

    # Group by seed family so dev levels share one scenario + screen cache and `heldout` stays disjoint.
    groups: dict[bool, list[str]] = {}
    for lv in level_list:
        use_ho = bool(heldout_seed or lv == HELDOUT_LEVEL)
        groups.setdefault(use_ho, []).append(lv)

    cases: dict[str, dict[str, Any]] = {}
    for use_ho, group_levels in groups.items():
        scenario = _draw_common_scenario(
            key,
            use_heldout_family=use_ho,
            n_exp=n_exp,
            nx_ccd=nx_ccd,
            ny_ccd=ny_ccd,
            test_per_ccd=test_per_ccd,
            exptime_s=exptime_s,
            screen_scale_m=screen_scale_m,
            max_screen_size_m=max_screen_size_m,
            kcrit=kcrit,
        )
        cache: dict[str, Any] = {}
        drift_trace: dict[str, Any] | None = None
        # Evaluate in progressive order so `drift` is available before `sparse_binaries`.
        order = sorted(
            group_levels,
            key=lambda lv: BENCHMARK_LEVELS.index(lv) if lv in BENCHMARK_LEVELS else len(BENCHMARK_LEVELS),
        )
        for lv in order:
            t0 = time.perf_counter()
            case, trace = _simulate_level_from_scenario(
                scenario,
                level=lv,
                n_photons=n_photons,
                stamp_size=stamp_size,
                cache=cache,
                drift_trace=drift_trace,
            )
            case["sim_elapsed_s"] = float(time.perf_counter() - t0)
            if lv == "drift":
                drift_trace = trace
            cases[lv] = case
    return {lv: cases[lv] for lv in level_list}


def evaluate_benchmark_case(
    fit_predict: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    case: Mapping[str, Any],
    *,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
) -> dict[str, Any]:
    """Run `fit_predict(train_stars, test_positions)` on a pre-generated case and score it."""
    t0 = time.perf_counter()
    if getattr(fit_predict, "_uses_oracle_truth", False):
        model_moments = np.asarray(fit_predict(case["train_truth"], case["test_truth"]), dtype=np.float64)
    else:
        model_moments = np.asarray(fit_predict(case["train_stars"], case["test_positions"]), dtype=np.float64)
    fit_elapsed_s = float(time.perf_counter() - t0)
    report = closure(
        case["test_truth"],
        model_moments,
        train_truth=case["train_truth"],
        train_star_density_per_arcmin2=case["conditions"]["train_star_density_per_arcmin2"],
        r_gal=r_gal,
        alpha_psf=alpha_psf,
    )
    f = report["frames"]
    sb = report["shear_bias"]
    wb = report["wiener_bound"]
    sh = report["shrinkage_bias"]
    headline = {
        "additive_shear_rms": float(sb["additive_shear_rms"]),
        "multiplicative_bias": float(sb["multiplicative_bias"]),
        "multiplicative_rms": float(sb["multiplicative_rms"]),
        "delta_xi_plus_1_10_arcmin": float(sb["delta_xi_plus_1_10_arcmin"]),
        "rms_e": float(f["total"]["rms_e"]),
        "rms_dT_over_T": float(f["total"]["rms"][0]),
        "wiener_rms_e": float(wb["mean_rms_e"]) if wb is not None else float("nan"),
        "wiener_pooled_rms_e": float(wb["mean_rms_e_pooled"]) if wb is not None else float("nan"),
        "ratio_to_wiener_rms_e": (
            float(wb["model_to_wiener_rms_ratio_e"]) if wb is not None else float("nan")
        ),
        "ratio_to_wiener_pooled_rms_e": (
            float(wb["model_to_wiener_pooled_rms_ratio_e"]) if wb is not None else float("nan")
        ),
        "shrinkage_slope_e": float(sh["slope_e"]),
        "rounding_at_3x_rms": float(sh["rounding_at_3x_rms"]),
        "edge_jump_rms_e": float(f["atmosphere"]["chip_edge"]["edge_jump_rms_e"]),
    }
    return {
        "level": case["level"],
        "heldout_seed": case["heldout_seed"],
        "fit_elapsed_s": fit_elapsed_s,
        "conditions": case["conditions"],
        "additivity_rms": case["additivity_rms"],
        "headline": headline,
        "closure": report,
    }


def _stat_dict(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = len(finite)
    if n == 0:
        return {"mean": float("nan"), "se": float("nan"), "std": float("nan"), "n": 0, "values": arr.tolist()}
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if n >= 2 else float("nan")
    se = float(std / np.sqrt(n)) if n >= 2 else float("nan")
    return {"mean": mean, "se": se, "std": std, "n": n, "values": arr.tolist()}


def summarize_evaluations(evals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-key evaluation dicts into means and standard errors across keys."""
    ev_list = list(evals)
    if not ev_list:
        return {"n_keys": 0, "headline": {}, "headline_se": {}, "summary": {}, "per_key": []}
    metric_keys = list(ev_list[0]["headline"].keys())
    summary: dict[str, dict[str, Any]] = {}
    headline: dict[str, float] = {}
    headline_se: dict[str, float] = {}
    for mk in metric_keys:
        vals = np.array([float(ev["headline"][mk]) for ev in ev_list], dtype=np.float64)
        st = _stat_dict(vals)
        summary[mk] = st
        headline[mk] = st["mean"]
        headline_se[mk] = st["se"]
    return {
        "level": ev_list[0]["level"],
        "heldout_seed": bool(ev_list[0]["heldout_seed"]),
        "n_keys": len(ev_list),
        "headline": headline,
        "headline_se": headline_se,
        "summary": summary,
        "per_key": ev_list,
    }


def paired_difference(
    a: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    b: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired differences ``a - b`` (mean, SE, z-score) across matched keys.

    Accepts either lists of per-key evaluations, single-level :func:`benchmark` reports, or
    multi-level :func:`benchmark` reports (recursing over shared levels). Negative mean
    on an error metric means model ``a`` beats model ``b`` on the same conditions and stars.
    """
    if isinstance(a, Mapping) and isinstance(b, Mapping) and "levels" in a and "levels" in b:
        return {lv: paired_difference(a["levels"][lv], b["levels"][lv]) for lv in a["levels"] if lv in b["levels"]}

    list_a = list(a["per_key"]) if isinstance(a, Mapping) and "per_key" in a else list(a)
    list_b = list(b["per_key"]) if isinstance(b, Mapping) and "per_key" in b else list(b)
    if len(list_a) != len(list_b):
        raise ValueError(f"Paired difference requires equal key counts, got {len(list_a)} vs {len(list_b)}")
    if not list_a:
        return {}

    metric_keys = list(list_a[0]["headline"].keys())
    out: dict[str, dict[str, Any]] = {}
    for mk in metric_keys:
        va = np.array([float(ev["headline"][mk]) for ev in list_a], dtype=np.float64)
        vb = np.array([float(ev["headline"][mk]) for ev in list_b], dtype=np.float64)
        st = _stat_dict(va - vb)
        se = st["se"]
        st["z_score"] = float(st["mean"] / se) if (np.isfinite(se) and se > 0.0) else float("nan")
        out[mk] = st
    return out


def benchmark(
    fit_predict: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    key: PRNGKeyArray,
    *,
    level: str | Sequence[str] = "jitter",
    baseline: Callable[[Mapping[str, Any], Mapping[str, Any]], Any] | None = None,
    n_keys: int = DEFAULT_N_KEYS,
    heldout_seed: bool = False,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 18,
    exptime_s: float = 200.0,
    n_photons: int = 40_000,
    stamp_size: int = 37,
    screen_scale_m: float = 0.5,
    max_screen_size_m: float = 512.0,
    kcrit: float | None = 0.2,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
) -> dict[str, Any]:
    """Score any PSF model ``fit_predict(train_stars, test_positions) -> moments`` with error bars.

    Parameters
    ----------
    fit_predict : callable
        Function taking ``(train_stars, test_positions)`` dicts and returning predicted moments
        ``[T, M1, M2]`` [arcsec^2] of shape ``(n_test, 3)``.
    key : PRNGKeyArray
        Base JAX PRNG key. Evaluates ``n_keys`` independent keys ``fold_in(key, 0..n_keys-1)``
        so increasing ``n_keys`` extends the exact same prefix of scenarios.
    level : str or Sequence[str], optional
        One difficulty level from ``BENCHMARK_LEVELS`` (``"optics"``, ``"atmosphere"``,
        ``"jitter"``, ``"chip_edges"``, ``"drift"``, ``"sparse_binaries"``) or ``"heldout"``,
        or ``"all"`` / a sequence of levels evaluated with common random numbers across levels.
    baseline : callable, optional
        Second ``fit_predict`` model evaluated on the exact same ``n_keys`` cases (same
        conditions, same stars) to compute ``paired_diff = fit_predict - baseline`` with its SE.
    n_keys : int, optional
        Number of independent observing-condition draws per level (default ``DEFAULT_N_KEYS``).
    heldout_seed : bool, optional
        Use the disjoint held-out seed family even on standard levels.

    Returns
    -------
    dict
        For a single level: ``"headline"`` (means), ``"headline_se"`` (standard errors),
        ``"summary"`` (mean, SE, std, values per metric), ``"per_key"`` (full per-key closures),
        ``"n_keys"``, ``"elapsed_s"``, ``"core_minutes"``, plus ``"baseline"`` and
        ``"paired_diff"`` when `baseline` is provided. For multiple levels: ``"levels"`` mapping
        each level to that dict plus ``"core_minutes_per_level"``.
    """
    import jax

    n_k = int(n_keys)
    if n_k < 1:
        raise ValueError(f"n_keys must be >= 1, got {n_k}")
    keys = [jax.random.fold_in(key, i) for i in range(n_k)]

    multi_level = (isinstance(level, str) and level == "all") or (not isinstance(level, str))
    if isinstance(level, str):
        level_list = list((*BENCHMARK_LEVELS, HELDOUT_LEVEL)) if level == "all" else [level]
    else:
        level_list = list(level)

    t_start = time.perf_counter()
    evals_main: dict[str, list[dict[str, Any]]] = {lv: [] for lv in level_list}
    evals_base: dict[str, list[dict[str, Any]]] = {lv: [] for lv in level_list}
    elapsed_by_level: dict[str, float] = {lv: 0.0 for lv in level_list}

    for ki in keys:
        if len(level_list) > 1:
            cases = generate_benchmark_ladder_cases(
                ki,
                levels=level_list,
                heldout_seed=heldout_seed,
                n_exp=n_exp,
                nx_ccd=nx_ccd,
                ny_ccd=ny_ccd,
                test_per_ccd=test_per_ccd,
                exptime_s=exptime_s,
                n_photons=n_photons,
                stamp_size=stamp_size,
                screen_scale_m=screen_scale_m,
                max_screen_size_m=max_screen_size_m,
                kcrit=kcrit,
            )
        else:
            lv0 = level_list[0]
            t0 = time.perf_counter()
            c0 = generate_benchmark_case(
                ki,
                level=lv0,
                heldout_seed=heldout_seed,
                n_exp=n_exp,
                nx_ccd=nx_ccd,
                ny_ccd=ny_ccd,
                test_per_ccd=test_per_ccd,
                exptime_s=exptime_s,
                n_photons=n_photons,
                stamp_size=stamp_size,
                screen_scale_m=screen_scale_m,
                max_screen_size_m=max_screen_size_m,
                kcrit=kcrit,
            )
            c0["sim_elapsed_s"] = float(time.perf_counter() - t0)
            cases = {lv0: c0}

        for lv in level_list:
            case = cases[lv]
            t_ev = time.perf_counter()
            ev_m = evaluate_benchmark_case(fit_predict, case, r_gal=r_gal, alpha_psf=alpha_psf)
            evals_main[lv].append(ev_m)
            if baseline is not None:
                ev_b = evaluate_benchmark_case(baseline, case, r_gal=r_gal, alpha_psf=alpha_psf)
                evals_base[lv].append(ev_b)
            elapsed_by_level[lv] += float(case.get("sim_elapsed_s", 0.0)) + float(time.perf_counter() - t_ev)

    total_elapsed = float(time.perf_counter() - t_start)

    def _pack_level(lv: str) -> dict[str, Any]:
        out = summarize_evaluations(evals_main[lv])
        out["elapsed_s"] = elapsed_by_level[lv]
        out["core_minutes"] = elapsed_by_level[lv] / 60.0
        if baseline is not None:
            out["baseline"] = summarize_evaluations(evals_base[lv])
            out["paired_diff"] = paired_difference(evals_main[lv], evals_base[lv])
        return out

    if not multi_level:
        return _pack_level(level_list[0])

    level_reports = {lv: _pack_level(lv) for lv in level_list}
    return {
        "n_keys": n_k,
        "elapsed_s": total_elapsed,
        "core_minutes": total_elapsed / 60.0,
        "core_minutes_per_level": {lv: level_reports[lv]["core_minutes"] for lv in level_list},
        "levels": level_reports,
    }
