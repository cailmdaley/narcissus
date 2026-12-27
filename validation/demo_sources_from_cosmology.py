"""Small end-to-end demo of cosmology-dependent source catalogues in Narcissus.

Builds a UNIONS-like lightcone on CPU (<=3 threads), draws discrete source
galaxies via `narcissus.galaxies.sources.sample_sources` at UNIONS r-band depth
(r < 24.5, SNR > 5, resolved radius > 0.42 arcsec -> n_eff ~ 8.8 arcmin^-2,
<z> ~ 0.68) with each effect switched on in turn (deflection, flux/size
magnification, source clustering, and all three together), and measures their
impact on counts, mean redshift, cosmic shear xi_+(theta), and galaxy-galaxy
lensing gamma_t(theta).

Runs in ~1-2 minutes on a laptop CPU.
"""

from __future__ import annotations

import time

import ducc0
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import treecorr

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering, population, sources

NTHREADS = 3
NSIDE = 256
LMAX = 512
Z_MAX = 2.0
N_SHELLS = 14


def unions_like_noise() -> population.NoiseModel:
    """UNIONS r-band MegaCam-like photometric noise and PSF size model.

    5-sigma point-source depth r ~ 24.5 (sky_noise = 0.0317 nmgy),
    MegaCam seeing FWHM ~ 0.70 arcsec (psf_hlr = 0.35 arcsec), 1.2 arcsec aperture.
    """
    return population.NoiseModel(
        sky_noise=jnp.array([0.0317]),
        aperture=jnp.array([1.20]),
        poisson_scale=jnp.array([0.005]),
        depth_scatter=jnp.array([0.08]),
        psf_hlr=jnp.asarray(0.35),
        psf_scatter=jnp.asarray(0.06),
        radius_scale=jnp.asarray(1.0),
        radius_noise=jnp.asarray(0.10),
    )


def unions_like_select(obs: dict[str, np.ndarray]) -> np.ndarray:
    """UNIONS-like r-band shape catalogue cut: r < 24.5, SNR > 5, resolved radius > 0.42 arcsec."""
    return (
        (obs["flux"][:, 0] > 0.0)
        & (obs["mag"][:, 0] < 24.5)
        & (obs["snr"][:, 0] > 5.0)
        & (obs["radius"] > 0.42)
    )


def main() -> None:
    t0 = time.perf_counter()
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    zb = theory.distance_grid(cosmo, 0.0, Z_MAX, num=N_SHELLS + 1)
    shells = theory.linear_windows(zb)
    cls = theory.shell_cls_from_pk(cosmo, shells, LMAX, theory.nonlinear_matter_power)

    lat = jax.random.normal(jax.random.key(2026), (len(shells), 2 * sht.nalm(LMAX) - (LMAX + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, lat, NSIDE, lmax=LMAX, ncorr=3, nthreads=NTHREADS))
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    kappa = np.asarray(
        lensing.born_lensing(
            jnp.asarray(deltas), z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff), cosmo.omega_m, quadrature=False
        ).kappa_shells
    )
    kappa_alm = np.stack(
        [np.asarray(lensing.kappa_to_alm(jnp.asarray(k), lmax=LMAX, nthreads=NTHREADS)) for k in kappa],
        axis=0,
    )
    print(f"Lightcone ready ({len(shells)} shells, nside={NSIDE}, lmax={LMAX}) in {time.perf_counter() - t0:.1f} s")

    # 300 deg^2 circular cap visibility mask for fast laptop demo
    npix = 12 * NSIDE * NSIDE
    theta_p = ducc0.healpix.Healpix_Base(NSIDE, "RING").pix2ang(np.arange(npix))[:, 0]
    cap_rad = np.arccos(1.0 - 300.0 / (41252.96 / 2.0))
    vis = (theta_p < cap_rad).astype(np.float64)

    # Lens sample on the same lightcone (z ~ 0.45, b_l = 1.7)
    z_l_grid = np.linspace(0.0, Z_MAX, 401)
    nz_l = np.exp(-0.5 * ((z_l_grid - 0.45) / 0.08) ** 2)
    lenses = clustering.sample_galaxies(
        deltas, shells, z_l_grid, nz_l, ngal=0.05, key=jax.random.key(77),
        bias=1.7, visibility=vis, nthreads=NTHREADS,
    )
    print(f"Lens sample: {lenses.size:,} galaxies (mean z = {lenses.z.mean():.3f})")

    tables = population.sed_tables(
        ("cfht_megacam-r",), z_max=Z_MAX + 0.2, dz=0.005, omega_m=float(cosmo.omega_m), h=float(cosmo.h)
    )
    noise = unions_like_noise()

    modes = [
        ("baseline", dict(source_clustering=False, deflection=False, magnification=False)),
        ("+deflection", dict(source_clustering=False, deflection=True, magnification=False)),
        ("+magnification", dict(source_clustering=False, deflection=False, magnification=True)),
        ("+defl+mag", dict(source_clustering=False, deflection=True, magnification=True)),
        ("+clustering", dict(source_clustering=True, deflection=False, magnification=False)),
        ("all", dict(source_clustering=True, deflection=True, magnification=True)),
    ]

    tc_gg = dict(min_sep=10.0, max_sep=120.0, nbins=6, sep_units="arcmin", bin_slop=0.15, num_threads=NTHREADS)
    tc_ng = dict(min_sep=10.0, max_sep=120.0, nbins=6, sep_units="arcmin", bin_slop=0.15, num_threads=NTHREADS)
    cat_l = treecorr.Catalog(ra=lenses.ra, dec=lenses.dec, ra_units="deg", dec_units="deg")

    print(f"\n{'Mode':<16} {'N_sel':>9} {'<z>':>7} {'xi+(15\')':>11} {'gt(15\')':>11} {'time':>6}")
    print("-" * 67)
    for name, flags in modes:
        t1 = time.perf_counter()
        src = sources.sample_sources(
            deltas,
            kappa_alm,
            shells,
            jax.random.key(100),
            tables=tables,
            detection_band="cfht_megacam-r",
            mag_limit=24.5,
            draw_mag_margin=0.8,
            noise=noise,
            select=unions_like_select,
            pop_bias=(lambda z: 0.9 + 0.3 * z, lambda z: 1.4 + 0.5 * z),
            visibility=vis,
            density_scale=0.02,  # ~190k selected sources for ~15s/mode on CPU
            shape_noise=False,
            nthreads=NTHREADS,
            **flags,
        )
        cat_s = treecorr.Catalog(
            ra=src.ra, dec=src.dec, g1=src.e1, g2=src.e2, w=src.weight, ra_units="deg", dec_units="deg"
        )
        gg = treecorr.GGCorrelation(**tc_gg)
        gg.process(cat_s)
        ng = treecorr.NGCorrelation(**tc_ng)
        ng.process(cat_l, cat_s)
        dt = time.perf_counter() - t1
        print(f"{name:<16} {src.size:9,d} {src.z.mean():7.4f} {gg.xip[0]:11.3e} {ng.xi[0]:11.3e} {dt:5.1f}s")

    print(f"\nTotal demo wall time: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
