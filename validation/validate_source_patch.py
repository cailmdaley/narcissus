"""Validate the handoff of a source catalogue to a flat-sky image simulator (`sources.flat_patch`, `sources.patch_catalog`).

Builds a lognormal lightcone (nside 512, lmax 1024, 14 shells), draws every galaxy to
r = 24.5 around one field, exports a 1 degree patch at 6 arcsec with its galaxy table, and
checks it three ways:

1. finite differences of the deflection against kappa and gamma, for patches of growing size;
2. the lensed galaxies against `apply_multiz_lensing_to_catalog`, which interpolates between
   the exported layers at each galaxy's redshift, if `multiz_lensing` and `fast_imsim` import;
3. the same galaxies, all put at one redshift, against
   `fast_imsim.lensing.apply_lensing_field_to_catalog` with that redshift's layer.

Both codes get the true positions, fluxes, sizes and shapes, and solve for the rest.

    python validation/validate_source_patch.py OUTPUT_DIR
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import ducc0
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import clustering, population, shapes, sources

NTHREADS = 4
NSIDE, LMAX = 512, 1024
Z_MAX, N_SHELLS = 2.0, 14
RA0, DEC0 = 180.0, 50.0
SHAPE, SCALE = (601, 601), 6.0


def lightcone():
    cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.06)
    shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, Z_MAX, num=N_SHELLS + 1))
    cls = theory.shell_cls_from_pk(cosmo, shells, LMAX, theory.nonlinear_matter_power)
    lat = jax.random.normal(jax.random.key(2026), (len(shells), 2 * sht.nalm(LMAX) - (LMAX + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, lat, NSIDE, lmax=LMAX, ncorr=3, nthreads=NTHREADS))
    z_eff, w_lens, chi, e_z = lensing.shell_lensing_geometry(cosmo, shells)
    kappa = lensing.born_lensing(jnp.asarray(deltas), z_eff, w_lens, chi, e_z, cosmo.omega_m, quadrature=False).kappa_shells
    kappa_alm = np.stack([np.asarray(lensing.kappa_to_alm(k, lmax=LMAX, nthreads=NTHREADS)) for k in kappa])
    return cosmo, shells, deltas, kappa_alm


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def flat_sky_residuals(patch):
    """rms of each flat-sky identity, over the rms of kappa (or of a shear component)."""
    h = patch["grid_scale_arcsec"]

    def d(f, axis):
        r = lambda n: np.roll(f, -n, axis)  # noqa: E731
        return ((8 * (r(1) - r(-1)) - (r(2) - r(-2))) / (12 * h))[:, 2:-2, 2:-2]

    ax, ay = patch["alpha_x"], patch["alpha_y"]
    kappa, g1, g2 = (patch[f][:, 2:-2, 2:-2] for f in ("kappa", "gamma1", "gamma2"))
    shear = np.hypot(rms(g1), rms(g2)) / np.sqrt(2.0)
    return {
        "kappa": rms((d(ax, 2) + d(ay, 1)) / 2 - kappa) / rms(kappa),
        "curl": rms((d(ay, 2) - d(ax, 1)) / 2) / rms(kappa),
        "gamma1": rms((d(ax, 2) - d(ay, 1)) / 2 - g1) / shear,
        "gamma2": rms((d(ax, 1) + d(ay, 2)) / 2 - g2) / shear,
    }


def compare(name, theirs, table, on):
    """Mean and rms of theirs minus ours for the galaxies `on`: arcsec, fractions of mu, flux and size, and shapes."""
    print(f"\n{name}: {on.sum()} galaxies")
    moved = np.hypot(table["x_obs"] - table["x_true"], table["y_obs"] - table["y_true"])[on]
    print(f"  Narcissus: rms deflection {rms(moved):.3f} arcsec, rms kappa {rms(table['kappa'][on]):.2e}, "
          f"rms g component {rms(np.stack([table['g1'][on], table['g2'][on]])):.2e}")
    g1, g2 = (np.asarray(theirs[f"gamma{i}"]) / (1.0 - np.asarray(theirs["kappa"])) for i in (1, 2))
    rows = {
        "x_obs [arcsec]": np.asarray(theirs["x_obs"]) - table["x_obs"],
        "y_obs [arcsec]": np.asarray(theirs["y_obs"]) - table["y_obs"],
        "mu [fraction]": np.asarray(theirs["mu"]) / table["mu"] - 1.0,
        "flux [fraction]": np.asarray(theirs["flux_obs"]) / table["flux"][:, 0] - 1.0,
        "hlr [fraction]": np.asarray(theirs["hlr_obs"]) / table["hlr"] - 1.0,
        "g1": g1 - table["g1"],
        "g2": g2 - table["g2"],
        "e1 sheared": np.asarray(theirs["g1_obs"]) - table["e1"],
        "e2 sheared": np.asarray(theirs["g2_obs"]) - table["e2"],
    }
    for label, diff in rows.items():
        diff = diff[on]
        extra = f"  rms/rms(g) {rms(diff) / rms(table[label][on]):.2e}" if label in ("g1", "g2") else ""
        print(f"  {label:<16} mean {diff.mean():+.2e}  rms {rms(diff):.2e}  max {np.abs(diff).max():.2e}{extra}")


def main(out: Path) -> None:
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    cosmo, shells, deltas, kappa_alm = lightcone()
    print(f"Lightcone: {len(shells)} shells in {time.perf_counter() - t0:.0f} s")

    s = int(np.argmin([abs(float(sh.zeff) - 0.8) for sh in shells]))
    print(f"\nFlat-sky identities, rms residual over rms signal, sources at z = {float(shells[s].zeff):.2f}, 1 arcmin grid")
    for dec0 in (0.0, 50.0, 75.0):
        for size in (1, 4, 8, 12, 16):
            n = size * 60 + 5
            p = sources.flat_patch(kappa_alm[s : s + 1], shells[s : s + 1], RA0, dec0, (n, n), 60.0,
                                   deltas=deltas[s : s + 1], nthreads=NTHREADS)
            print(f"  dec {dec0:4.0f}  {size:3d} deg  " + "  ".join(f"{k} {v:.4f}" for k, v in flat_sky_residuals(p).items()), flush=True)

    t1 = time.perf_counter()
    patch = sources.flat_patch(kappa_alm, shells, RA0, DEC0, SHAPE, SCALE, deltas=deltas, nthreads=NTHREADS)
    print(f"\n1 degree patch at {SCALE:g} arcsec in {time.perf_counter() - t1:.0f} s: "
          + "  ".join(f"{k} {v:.4f}" for k, v in flat_sky_residuals(patch).items()))

    # Every galaxy to the depth of the draw, over a disc that covers the corners of the patch.
    colat, lon = ducc0.healpix.Healpix_Base(NSIDE, "RING").pix2ang(np.arange(12 * NSIDE**2)).T
    d0, r0 = np.radians(DEC0), np.radians(RA0)
    cos_sep = np.sin(colat) * np.cos(lon - r0) * np.cos(d0) + np.cos(colat) * np.sin(d0)
    tables = population.sed_tables(("cfht_megacam-r",), z_max=Z_MAX + 0.2, dz=0.005, omega_m=float(cosmo.omega_m), h=float(cosmo.h))
    cat = sources.sample_sources(
        deltas, kappa_alm, shells, jax.random.key(100), tables=tables, mag_limit=24.5, draw_mag_margin=0.0,
        select=lambda obs: np.ones(len(obs["z"]), dtype=bool),
        pop_bias=(lambda z: 0.9 + 0.3 * z, lambda z: 1.4 + 0.5 * z),
        visibility=(cos_sep > np.cos(np.radians(0.85))).astype(float), nthreads=NTHREADS,
    )
    table = sources.patch_catalog(cat, RA0, DEC0)
    np.savez(out / "patch_fields.npz", **{k: v.astype(np.float32) if np.ndim(v) == 3 else v for k, v in patch.items()})
    np.savez(out / "patch_galaxies.npz", **table)
    half = -patch["origin_x_arcsec"] - 60.0
    on = np.max(np.abs([table[k] for k in ("x_true", "y_true", "x_obs", "y_obs")]), axis=0) < half
    print(f"Galaxies: {cat.size} drawn, {on.sum()} at least 1 arcmin inside the patch; wrote {out}")

    try:
        from fast_imsim.lensing import LensingField2D, apply_lensing_field_to_catalog
        from multiz_lensing import apply_multiz_lensing_to_catalog
    except ImportError as err:
        print(f"\nNo comparison with fast_imsim: {err}")
        return

    grid = {k: patch[k] for k in ("grid_scale_arcsec", "origin_x_arcsec", "origin_y_arcsec")}
    layers = [
        LensingField2D(**{f: jnp.asarray(patch[f][i]) for f in ("kappa", "gamma1", "gamma2", "alpha_x", "alpha_y")}, **grid)
        for i in range(len(shells))
    ]

    def unlensed(t):
        return (t["x_true"], t["y_true"], t["flux_true"][:, 0], t["hlr_true"], t["e1_int"], t["e2_int"])

    theirs = apply_multiz_lensing_to_catalog(
        layers, None, *unlensed(table), z_gal=table["z"], z_src=patch["z_src"], interp_z=True, boundary="clip"
    )
    compare("multiz_lensing, continuous redshift", vars(theirs), table, on)

    z_one = float(shells[s].zeff)
    plane = clustering.lens_galaxies(cat.ra_true, cat.dec_true, np.full(cat.size, z_one), kappa_alm, shells, nthreads=NTHREADS)
    g1, g2 = plane.gamma1 / (1.0 - plane.kappa), plane.gamma2 / (1.0 - plane.kappa)
    turn = sources._to_patch_axes(plane.ra, plane.dec, RA0, DEC0)
    g = (g1 + 1j * g2) * turn**2
    x, y = sources._gnomonic_project_west_north(plane.ra, plane.dec, RA0, DEC0)
    e1, e2 = shapes.compose_ellipticity(table["e1_int"], table["e2_int"], g.real, g.imag)
    single = table | {
        "x_obs": x / sources._ARCSEC, "y_obs": y / sources._ARCSEC, "kappa": plane.kappa, "mu": plane.magnification,
        "g1": g.real, "g2": g.imag, "e1": e1, "e2": e2,
        "flux": table["flux_true"] * plane.magnification[:, None], "hlr": table["hlr_true"] * np.sqrt(plane.magnification),
    }
    theirs = apply_lensing_field_to_catalog(layers[s], *map(jnp.asarray, unlensed(table)), boundary="clip")
    on &= np.maximum(np.abs(single["x_obs"]), np.abs(single["y_obs"])) < half
    compare(f"fast_imsim, one plane at z = {z_one:.2f}", vars(theirs), single, on)
    print(f"\nTotal {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
