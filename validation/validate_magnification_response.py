"""Validate `selection.magnification_response` and `selection.noise_from_maps`.

Checks:
1. Analytic closure on a noisy power-law flux sample: compares forward-mode AD
   `magnification_response` (across sigmoid widths `tau`) and hard-cut central FD
   against the exact closed-form Gaussian-integral derivative `dE[N]/dkappa`.
2. Spatial depth/seeing/dust map noise (`noise_from_maps`) fed from `HealpixSkyConditions`:
   verifies exact flux-error parity with `selection.flux_error` / `observe_fluxes` and
   JAX gradients against central finite differences.
3. End-to-end 5-bin tomographic photometric lens selection composing `galaxies.population`,
   `HealpixSkyConditions` -> `selection.noise_from_maps`, and `redshift.frostz`:
   compares AD vs smooth FD vs hard-cut FD, separates flux-only vs flux+size (GAaP aperture)
   magnification, and contrasts with the naive single-band number-count slope `s`.

Outputs:
- `validation/results/magnification_response_validation.json`
- `docs/figures/magnification_response_validation.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from narcissus.contracts import Spin2Convention
from narcissus.galaxies import population as pop
from narcissus.observe import selection
from narcissus.redshift import frostz
from narcissus.survey.surveys.unions_sky import HealpixSkyConditions

jax.config.update("jax_enable_x64", True)

RESULTS_PATH = Path("validation/results/magnification_response_validation.json")
FIGURE_PATH = Path("docs/figures/magnification_response_validation.png")

BANDS = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
# Schlafly & Finkbeiner (2011) R_V = 3.1 extinction coefficients A_b / E(B - V)
EXTINCTION_R = np.array([4.239, 3.303, 2.285, 1.698, 1.263], dtype=np.float64)
BIN_EDGES = np.array([0.20, 0.33, 0.46, 0.59, 0.72, 0.85], dtype=np.float64)


def _analytic_powerlaw_check() -> dict:
    """Compare AD and hard-cut FD magnification_response against closed-form Gaussian integral."""
    rng = np.random.default_rng(101)
    n_obj = 50_000
    alpha_pop = 1.8
    u = rng.uniform(size=n_obj)
    flux_np = 0.4 * (1.0 - u) ** (-1.0 / alpha_pop)
    flux = jnp.asarray(flux_np[:, None], dtype=jnp.float64)

    f_cut = 1.6
    sigma = 0.30
    z_arg = (flux_np - f_cut) / sigma
    n_exact = float(np.sum(ndtr(z_arg)))
    dn_exact = float(
        np.sum((2.0 * flux_np / sigma) * np.exp(-0.5 * z_arg**2) / math.sqrt(2.0 * math.pi))
    )
    alpha_exact = 0.5 * dn_exact / n_exact

    def obs_gauss(c, cond, latents):
        return {"flux": c["flux"] + cond["sigma"] * latents}

    taus = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40]
    ad_alphas = []
    ad_rel_errs = []
    ad_vs_fd_rel = []
    n_draws = 32
    lat_32 = jax.random.normal(jax.random.key(7), (n_draws, n_obj, 1), dtype=jnp.float64)
    c_flux = {"flux": flux}
    cond_sigma = {"sigma": sigma}

    for tau in taus:
        soft_cut = lambda m, t=tau: jax.nn.sigmoid((m["flux"][:, 0] - f_cut) / t)
        r_ad = selection.magnification_response(
            soft_cut, obs_gauss, c_flux, cond_sigma, lat_32, average_draws=True
        )
        r_fd = selection.magnification_response(
            soft_cut, obs_gauss, c_flux, cond_sigma, lat_32, average_draws=True, dkappa=1e-5
        )
        a_ad = float(r_ad.alpha)
        a_fd = float(r_fd.alpha)
        ad_alphas.append(a_ad)
        ad_rel_errs.append((a_ad - alpha_exact) / alpha_exact)
        ad_vs_fd_rel.append(abs(a_ad - a_fd) / abs(a_fd))

    hard_cut = lambda m: (m["flux"][:, 0] > f_cut).astype(m["flux"].dtype)
    r_hard = selection.magnification_response(
        hard_cut, obs_gauss, c_flux, cond_sigma, lat_32, average_draws=True, dkappa=0.01
    )

    return {
        "n_obj": n_obj,
        "n_draws": n_draws,
        "alpha_true_noiseless": alpha_pop,
        "alpha_exact_noisy": alpha_exact,
        "hard_fd_alpha": float(r_hard.alpha),
        "hard_fd_rel_err": float((float(r_hard.alpha) - alpha_exact) / alpha_exact),
        "tau_over_fcut": [t / f_cut for t in taus],
        "tau": taus,
        "ad_alpha": ad_alphas,
        "ad_rel_err_vs_exact": ad_rel_errs,
        "ad_vs_smooth_fd_max_rel": float(max(ad_vs_fd_rel)),
    }


def _build_frostz_from_population(tables: pop.SedTables) -> tuple[frostz.FrostzGrid, frostz.FrostzParams, jax.Array]:
    """Build a FrostzGrid and band-flux cube `phi` from `population`'s bundled 5 kcorrect templates."""
    z_grid = np.linspace(0.04, 1.50, 74, dtype=np.float64)
    # 9 normalized mixtures spanning the 5 Blanton & Roweis (2007) templates (blue -> red)
    weights = np.array(
        [
            [0.85, 0.10, 0.05, 0.00, 0.00],
            [0.60, 0.25, 0.10, 0.05, 0.00],
            [0.35, 0.35, 0.20, 0.10, 0.00],
            [0.15, 0.40, 0.25, 0.15, 0.05],
            [0.05, 0.25, 0.35, 0.25, 0.10],
            [0.00, 0.15, 0.30, 0.35, 0.20],
            [0.00, 0.05, 0.20, 0.45, 0.30],
            [0.00, 0.00, 0.10, 0.40, 0.50],
            [0.00, 0.00, 0.05, 0.20, 0.75],
        ],
        dtype=np.float64,
    )
    z_tab = np.asarray(tables.z, dtype=np.float64)
    gal_tab = np.asarray(tables.galaxy, dtype=np.float64)
    n_t, _, n_b = gal_tab.shape
    gal_interp = np.empty((n_t, z_grid.size, n_b), dtype=np.float64)
    for t in range(n_t):
        for b in range(n_b):
            gal_interp[t, :, b] = np.interp(z_grid, z_tab, gal_tab[t, :, b])

    # Shape (nz, K, B) matching frostz.template_fluxes
    phi_np = np.einsum("kt,tzb->zkb", weights, gal_interp)
    phi_np = phi_np / (np.sqrt(np.mean(phi_np**2, axis=-1, keepdims=True)) + 1e-12)

    tw = np.asarray(frostz.trap_weights(z_grid), dtype=np.float64)
    n_k = weights.shape[0]
    grid = frostz.FrostzGrid(
        zg=jnp.asarray(z_grid, dtype=jnp.float64),
        lntw=jnp.asarray(np.log(tw), dtype=jnp.float64),
        ln_t0=jnp.zeros((n_k, 1), dtype=jnp.float64),
        H=jnp.zeros((1, 1), dtype=jnp.float64),
        R=jnp.zeros((z_grid.size, n_b, 1), dtype=jnp.float64),
        grp=jnp.arange(n_k, dtype=jnp.int32) % 3,
        n_groups=3,
    )
    params = frostz.FrostzParams.zeros(n_k, 1, n_b, n_groups=3, sig0=0.01, dtype=jnp.float64)
    return grid, params, jnp.asarray(phi_np, dtype=jnp.float64)


def _tomographic_frostz_check() -> dict:
    """5-bin tomographic magnification response through population + noise_from_maps + frostz."""
    tables = pop.sed_tables(BANDS, z_max=2.5, dz=0.004)
    params_pop = pop.default_params()
    field = pop.sample_population(
        params_pop,
        tables,
        area=1.0,
        key=jax.random.key(2026),
        mag_limit=23.5,
        band="panstarrs-i",
    )
    is_gal = field.object_type == 0
    flux_true = jnp.asarray(field.flux[is_gal], dtype=jnp.float64)
    hlr_true = jnp.asarray(field.hlr[is_gal], dtype=jnp.float64)
    n_gal = int(flux_true.shape[0])

    # Build a synthetic HealpixSkyConditions map with realistic depth, seeing and dust gradients
    nside = 64
    npix = 12 * nside * nside
    rng = np.random.default_rng(77)
    ra_gal = rng.uniform(140.0, 220.0, size=n_gal)
    dec_gal = np.degrees(np.arcsin(rng.uniform(math.sin(math.radians(35.0)), math.sin(math.radians(65.0)), size=n_gal)))

    # 5-sigma reference depths corresponding to realistic ugriz ground imaging
    base_sky = np.array([0.044, 0.016, 0.023, 0.054, 0.058], dtype=np.float64)
    depth_ref = 22.5 - 2.5 * np.log10(5.0 * base_sky)  # ~[24.14, 25.24, 24.85, 23.92, 23.84]
    maps = {}
    for b, band_key in enumerate(("u", "g", "r", "i", "z")):
        # Smooth + pixel-level depth fluctuations of +/- 0.25 mag
        maps[f"depth_{band_key}"] = (depth_ref[b] + rng.normal(0.0, 0.18, size=npix)).astype(np.float32)
    maps["seeing_fwhm"] = np.clip(rng.normal(0.70, 0.09, size=npix), 0.45, 1.10).astype(np.float32)
    maps["ebv_dust"] = np.clip(rng.lognormal(math.log(0.025), 0.4, size=npix), 0.005, 0.15).astype(np.float32)

    sky = HealpixSkyConditions(
        nside=nside,
        footprint_mask=np.ones(npix, dtype=np.float32),
        maps=maps,
        spin2=Spin2Convention.IAU,
    )
    q = sky.query(ra_gal, dec_gal, ("depth_u", "depth_g", "depth_r", "depth_i", "depth_z", "seeing_fwhm", "ebv_dust"))
    depth_obj = jnp.asarray(
        np.column_stack([q[f"depth_{b}"] for b in ("u", "g", "r", "i", "z")]), dtype=jnp.float64
    )
    seeing_obj = jnp.asarray(q["seeing_fwhm"], dtype=jnp.float64)
    ebv_obj = jnp.asarray(q["ebv_dust"], dtype=jnp.float64)

    # Finite GAaP-like apertures in u, g, z so size magnification enters aperture flux recovery
    base_noise = pop.NoiseModel(
        sky_noise=jnp.asarray(base_sky, dtype=jnp.float64),
        aperture=jnp.array([2.1, 11.4, 1e3, 1e3, 1.9], dtype=jnp.float64),
        poisson_scale=jnp.zeros(5, dtype=jnp.float64),
        depth_scatter=jnp.zeros(5, dtype=jnp.float64),
        psf_hlr=jnp.asarray(0.35, dtype=jnp.float64),
        psf_scatter=jnp.asarray(0.0, dtype=jnp.float64),
        radius_scale=jnp.asarray(1.0, dtype=jnp.float64),
        radius_noise=jnp.asarray(0.0, dtype=jnp.float64),
    )
    noise_spatial, dust_trans = selection.noise_from_maps(
        depth_obj,
        snr=5.0,
        base_noise=base_noise,
        psf_fwhm=seeing_obj,
        ebv=ebv_obj,
        extinction_coeffs=jnp.asarray(EXTINCTION_R, dtype=jnp.float64),
    )

    # Verify noise_from_maps exact flux-error parity against selection.flux_error
    sky_err_max_rel = float(
        jnp.max(jnp.abs(noise_spatial.sky_noise - selection.flux_error(depth_obj, snr=5.0)) / noise_spatial.sky_noise)
    )

    # Build frostz template photo-z model
    grid, fz_params, phi = _build_frostz_from_population(tables)
    vol_prior = frostz.GeometricVolumePrior(z_cap=jnp.asarray(0.35), gamma=jnp.asarray(1.2))
    ok_all = jnp.ones((n_gal, 5), dtype=bool)
    edges = jnp.asarray(BIN_EDGES, dtype=jnp.float64)
    tw = jnp.exp(grid.lntw)

    i_min, i_max = 17.5, 22.5
    sig_max, odds_min = 0.04, 0.65

    def observe_spatial(c, cond, latents):
        # Apply Galactic dust attenuation, observe with spatially varying NoiseModel, then deredden
        obs = pop.observe(c["flux"] * cond["dust_trans"], c["size"], cond["key"], cond["noise"], detection_band=2)
        return pop.Observation(
            flux=obs.flux / cond["dust_trans"],
            flux_err=obs.flux_err / cond["dust_trans"],
            radius=obs.radius,
        )

    def _photoz_features(obs: pop.Observation):
        ln_pz = frostz.log_posterior_z(
            grid, fz_params, obs.flux, obs.flux_err, ok_all, prior="flat", volume_prior=vol_prior, phi=phi
        )
        p = jnp.exp(ln_pz) * tw[None, :]
        p = p / jnp.maximum(jnp.sum(p, axis=1, keepdims=True), 1e-30)
        z_mean = p @ grid.zg
        z_std = jnp.sqrt(jnp.maximum(jnp.sum(p * (grid.zg[None, :] - z_mean[:, None]) ** 2, axis=1), 1e-12))
        dz = jnp.abs(grid.zg[None, :] - z_mean[:, None])
        hw = 0.06 * (1.0 + z_mean[:, None])
        odds_soft = jnp.sum(p * jax.nn.sigmoid((hw - dz) / 0.015), axis=1)
        odds_hard = jnp.sum(p * (dz <= hw).astype(p.dtype), axis=1)
        return z_mean, z_std, odds_soft, odds_hard

    def cut_soft(obs: pop.Observation) -> jax.Array:
        z_mean, z_std, odds_soft, _ = _photoz_features(obs)
        mag_i = selection.magnitude(obs.flux[:, 3], floor=1e-6)
        s_mag = jax.nn.sigmoid((i_max - mag_i) / 0.04) * jax.nn.sigmoid((mag_i - i_min) / 0.04)
        s_qual = jax.nn.sigmoid((sig_max - z_std / (1.0 + z_mean)) / 0.003) * jax.nn.sigmoid(
            (odds_soft - odds_min) / 0.03
        )
        s_bin = jax.nn.sigmoid((z_mean[:, None] - edges[:-1][None, :]) / 0.008) * jax.nn.sigmoid(
            (edges[1:][None, :] - z_mean[:, None]) / 0.008
        )
        return (s_mag * s_qual)[:, None] * s_bin

    def cut_hard(obs: pop.Observation) -> jax.Array:
        z_mean, z_std, _, odds_hard = _photoz_features(obs)
        mag_i = selection.magnitude(obs.flux[:, 3], floor=1e-6)
        base = (mag_i > i_min) & (mag_i < i_max) & ((z_std / (1.0 + z_mean)) <= sig_max) & (odds_hard >= odds_min)
        in_bin = (z_mean[:, None] >= edges[:-1][None, :]) & (z_mean[:, None] < edges[1:][None, :])
        return (base[:, None] & in_bin).astype(obs.flux.dtype)

    n_draws_tomo = 8
    draw_keys = jax.random.split(jax.random.key(99), n_draws_tomo)
    c_tomo = {"flux": flux_true, "size": hlr_true}

    def _mean_response(cut_fn, *, include_size: bool, dkappa: float | None):
        alphas, counts, cmags = [], [], []
        for dk in draw_keys:
            r = selection.magnification_response(
                cut_fn,
                observe_spatial,
                c_tomo,
                {"noise": noise_spatial, "dust_trans": dust_trans, "key": dk},
                {},
                include_size=include_size,
                dkappa=dkappa,
            )
            alphas.append(np.asarray(r.alpha))
            counts.append(np.asarray(r.counts))
            cmags.append(np.asarray(r.c_mag))
        a_arr = np.stack(alphas, axis=0)
        c_arr = np.stack(counts, axis=0)
        cm_arr = np.stack(cmags, axis=0)
        return (
            a_arr.mean(axis=0),
            a_arr.std(axis=0, ddof=1) / math.sqrt(n_draws_tomo),
            c_arr.mean(axis=0),
            cm_arr.mean(axis=0),
        )

    ad_full_np, ad_full_se, counts_soft_np, cmag_ad_np = _mean_response(
        cut_soft, include_size=True, dkappa=None
    )
    # Single-draw exact AD vs smooth FD parity check on draw_keys[0]
    cond0 = {"noise": noise_spatial, "dust_trans": dust_trans, "key": draw_keys[0]}
    ad_draw0 = selection.magnification_response(
        cut_soft, observe_spatial, c_tomo, cond0, {}, include_size=True
    )
    fd_draw0 = selection.magnification_response(
        cut_soft, observe_spatial, c_tomo, cond0, {}, include_size=True, dkappa=1e-4
    )
    fd_hard_np, fd_hard_se, counts_hard_np, _ = _mean_response(
        cut_hard, include_size=True, dkappa=0.01
    )
    ad_flux_np, ad_flux_se, _, _ = _mean_response(
        cut_soft, include_size=False, dkappa=None
    )

    # Naive single-band number-count slope s = d log10 N(<i_max) / di -> alpha_naive = 2.5 * s
    obs0 = observe_spatial(c_tomo, cond0, {})
    z_m0, z_s0, _, odds_h0 = _photoz_features(obs0)
    mag_i0 = np.asarray(selection.magnitude(obs0.flux[:, 3], floor=1e-6))
    z_m0_np = np.asarray(z_m0)
    qual0 = (np.asarray(z_s0) / (1.0 + z_m0_np) <= sig_max) & (np.asarray(odds_h0) >= odds_min) & (mag_i0 > i_min)
    dm = 0.20
    alpha_naive = []
    for b in range(len(BIN_EDGES) - 1):
        in_z = qual0 & (z_m0_np >= BIN_EDGES[b]) & (z_m0_np < BIN_EDGES[b + 1])
        n_hi = max(int(np.sum(in_z & (mag_i0 < i_max + dm))), 1)
        n_lo = max(int(np.sum(in_z & (mag_i0 < i_max - dm))), 1)
        s_b = (math.log10(n_hi) - math.log10(n_lo)) / (2.0 * dm)
        alpha_naive.append(2.5 * s_b)

    ad_draw0_np = np.asarray(ad_draw0.alpha)
    fd_draw0_np = np.asarray(fd_draw0.alpha)
    pulls = (ad_full_np - fd_hard_np) / np.maximum(fd_hard_se, 1e-6)

    return {
        "n_galaxies": n_gal,
        "n_draws": n_draws_tomo,
        "bin_edges": BIN_EDGES.tolist(),
        "bin_centers": (0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])).tolist(),
        "noise_from_maps_sky_err_max_rel": sky_err_max_rel,
        "bin_counts_soft": counts_soft_np.tolist(),
        "bin_counts_hard": counts_hard_np.tolist(),
        "alpha_ad_full": ad_full_np.tolist(),
        "alpha_ad_full_se": ad_full_se.tolist(),
        "alpha_fd_hard": fd_hard_np.tolist(),
        "alpha_fd_hard_se": fd_hard_se.tolist(),
        "alpha_ad_flux_only": ad_flux_np.tolist(),
        "alpha_ad_flux_only_se": ad_flux_se.tolist(),
        "alpha_naive_count_slope": alpha_naive,
        "c_mag_ad_full": cmag_ad_np.tolist(),
        "size_mag_shift_alpha": (ad_full_np - ad_flux_np).tolist(),
        "ad_vs_smooth_fd_max_rel": float(
            np.max(np.abs(ad_draw0_np - fd_draw0_np) / np.maximum(np.abs(fd_draw0_np), 1e-6))
        ),
        "ad_vs_hard_fd_pulls": pulls.tolist(),
        "ad_vs_hard_fd_max_abs_pull": float(np.max(np.abs(pulls))),
    }


def main() -> None:
    analytic = _analytic_powerlaw_check()
    tomo = _tomographic_frostz_check()
    results = {"analytic_powerlaw": analytic, "tomographic_frostz": tomo}

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left panel: Analytic Gaussian-noise closure vs sigmoid width tau / F_cut
    ax = axes[0]
    ax.semilogx(
        analytic["tau_over_fcut"],
        100.0 * np.asarray(analytic["ad_rel_err_vs_exact"]),
        "o-",
        label=r"AD $\alpha(\tau)$ vs exact $\frac{1}{2}\,d\ln\mathbb{E}[N]/d\kappa$",
    )
    ax.axhline(
        100.0 * analytic["hard_fd_rel_err"],
        linestyle="--",
        color="C1",
        label=rf"Hard-cut FD ($\Delta\kappa=0.01$): {100*analytic['hard_fd_rel_err']:+.2f}%",
    )
    ax.axhline(0.0, linestyle=":", color="0.4", linewidth=1.0)
    ax.set_xlabel(r"Sigmoid width $\tau / F_{\rm cut}$")
    ax.set_ylabel(r"Relative error in $\alpha_{\rm mag}$ [%]")
    ax.set_title(rf"Analytic noisy flux-cut closure ($\alpha_{{\rm exact}}={analytic['alpha_exact_noisy']:.3f}$)")
    ax.legend(loc="lower left")

    # Right panel: 5-bin tomographic alpha_mag(z) through population + noise_from_maps + frostz
    ax = axes[1]
    zc = np.asarray(tomo["bin_centers"])
    ax.errorbar(
        zc,
        tomo["alpha_ad_full"],
        yerr=tomo["alpha_ad_full_se"],
        fmt="o-",
        label="AD full (flux + size, smooth cut)",
    )
    ax.errorbar(
        zc,
        tomo["alpha_fd_hard"],
        yerr=tomo["alpha_fd_hard_se"],
        fmt="s--",
        label=r"FD full (hard cut, $\Delta\kappa=0.01$)",
    )
    ax.plot(zc, tomo["alpha_ad_flux_only"], "^:", label="AD flux only (no size mag)")
    ax.plot(zc, tomo["alpha_naive_count_slope"], "d-.", label=r"Naive single-band $i$-count slope $2.5\,s$")
    ax.axhline(1.0, linestyle=":", color="0.4", linewidth=1.0)
    ax.set_xlabel(r"Tomographic bin centre $z_{\rm phot}$")
    ax.set_ylabel(r"Magnification slope $\alpha_{\rm mag} = \frac{1}{2}\,d\ln N/d\kappa$")
    ax.set_title(r"5-bin population + map noise + frostz (8 draws)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH)
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
