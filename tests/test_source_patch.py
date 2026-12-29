"""Tests for the handoff of a source catalogue and its lensing fields to image simulators (`narcissus.galaxies.sources`)."""

from __future__ import annotations

import dataclasses

import ducc0
import jax
import numpy as np
import pytest

from narcissus.contracts.truth import Spin2Convention
from narcissus.galaxies import clustering, shapes, sources
from test_sources import small_lightcone  # noqa: F401  (fixture: 4 shells, nside 32, lmax 64)

jax.config.update("jax_enable_x64", True)

# Far from the equator, where local north turns fastest across a patch.
RA0, DEC0 = 150.0, 60.0
SHAPE, SCALE = (61, 71), 360.0
FIELDS = ("kappa", "gamma1", "gamma2", "alpha_x", "alpha_y")


@pytest.fixture(scope="module")
def patch(small_lightcone):  # noqa: F811
    lc = small_lightcone
    return sources.flat_patch(lc["kappa_alm"], lc["shells"], RA0, DEC0, SHAPE, SCALE, deltas=lc["deltas"])


def _sample(lc, **kwargs):
    base = ducc0.healpix.Healpix_Base(lc["nside"], "RING")
    colat, lon = base.pix2ang(np.arange(12 * lc["nside"] ** 2)).T
    near = np.sin(colat) * np.cos(lon - np.radians(RA0)) * np.cos(np.radians(DEC0)) + np.cos(colat) * np.sin(np.radians(DEC0))
    shear_fl, _ = clustering._born_factors(lc["lmax"])
    ia_alm = np.stack([np.stack([-0.5 * shear_fl * k, 0.0 * k]) for k in lc["kappa_alm"]])
    return sources.sample_sources(
        lc["deltas"], lc["kappa_alm"], lc["shells"], jax.random.key(5), tables=lc["tables"], mag_limit=23.0,
        draw_mag_margin=0.5, density_scale=4e-3, visibility=(near > np.cos(np.radians(3.0))).astype(float),
        ia_alm=ia_alm, **kwargs,
    )


@pytest.fixture(scope="module")
def catalog(small_lightcone):  # noqa: F811
    return _sample(small_lightcone)


def _interpolate(patch, table):
    """Each field at each galaxy on the grid: bilinear at its observed position, linear in `z_src`."""
    fx = (table["x_obs"] - patch["origin_x_arcsec"]) / patch["grid_scale_arcsec"]
    fy = (table["y_obs"] - patch["origin_y_arcsec"]) / patch["grid_scale_arcsec"]
    on = (fx >= 0) & (fx < SHAPE[1] - 1) & (fy >= 0) & (fy < SHAPE[0] - 1)
    fx, fy, z = fx[on], fy[on], np.clip(table["z"][on], patch["z_src"][0], patch["z_src"][-1])
    ix, iy = fx.astype(int), fy.astype(int)
    iz = np.minimum(np.searchsorted(patch["z_src"], z, side="right") - 1, len(patch["z_src"]) - 2)
    wx, wy, wz = fx - ix, fy - iy, (z - patch["z_src"][iz]) / np.diff(patch["z_src"])[iz]
    out = {
        f: sum(
            np.abs(1 - a - wz) * np.abs(1 - b - wy) * np.abs(1 - c - wx) * patch[f][iz + a, iy + b, ix + c]
            for a in (0, 1) for b in (0, 1) for c in (0, 1)
        )
        for f in FIELDS
    }
    return on, out


def _rms(v):
    return np.sqrt(np.mean(np.square(v)))


def test_patch_layout(patch, small_lightcone):  # noqa: F811
    shells = small_lightcone["shells"]
    assert set(patch) == {
        "z_edges", "z_mid", "z_src", "delta_shells", *FIELDS, "grid_scale_arcsec", "origin_x_arcsec", "origin_y_arcsec",
    }
    assert patch["z_edges"].shape == (len(shells) + 1,)
    np.testing.assert_allclose(patch["z_edges"][1:-1], 0.5 * (patch["z_src"][1:] + patch["z_src"][:-1]), rtol=1e-12)
    for f in ("delta_shells", *FIELDS):
        assert patch[f].shape == (len(shells), *SHAPE)
    # `deltas` and `delta_alm` give the same field when the maps are band-limited.
    lc, alm = small_lightcone, small_lightcone["kappa_alm"][1:2]
    colat, lon = ducc0.healpix.Healpix_Base(lc["nside"], "RING").pix2ang(np.arange(12 * lc["nside"] ** 2)).T
    maps = clustering._synthesis_at(alm, 0, np.degrees(lon), 90.0 - np.degrees(colat), 1)
    from_maps, from_alm = (sources.flat_patch(alm, shells[1:2], RA0, DEC0, (9, 9), 1800.0, **d) for d in (dict(deltas=maps), dict(delta_alm=alm)))
    np.testing.assert_allclose(from_alm["delta_shells"], from_alm["kappa"], atol=1e-12)
    np.testing.assert_allclose(from_maps["delta_shells"], from_alm["delta_shells"], atol=2e-3 * _rms(maps))


def test_fields_obey_the_flat_sky_equations(patch):
    """Fourth-order differences of `alpha` give kappa and gamma to 0.5% rms on 6 x 7 degrees at declination 60."""
    def d(f, axis):
        r = lambda n: np.roll(f, -n, axis)  # noqa: E731
        return ((8 * (r(1) - r(-1)) - (r(2) - r(-2))) / (12 * SCALE))[:, 2:-2, 2:-2]

    ax, ay = patch["alpha_x"], patch["alpha_y"]
    kappa, g1, g2 = (patch[f][:, 2:-2, 2:-2] for f in ("kappa", "gamma1", "gamma2"))
    tol = 5e-3 * _rms(kappa)
    assert _rms((d(ax, 2) + d(ay, 1)) / 2 - kappa) < tol
    assert _rms((d(ax, 2) - d(ay, 1)) / 2 - g1) < tol
    assert _rms((d(ax, 1) + d(ay, 2)) / 2 - g2) < tol
    assert _rms(d(ay, 2) - d(ax, 1)) < tol


def test_galaxy_table_matches_the_layers(patch, catalog):
    """The bilinear error is at most (l h)^2 / 8 per axis, 0.15% per axis at l = 64 and h = 6 arcmin."""
    t = sources.patch_catalog(catalog, RA0, DEC0)
    on, at = _interpolate(patch, t)
    assert on.sum() > 200
    assert len(t["x_obs"]) == catalog.size > on.sum()  # galaxies off the grid stay in the table
    assert t["reduced_shear"]
    to_shear = 1.0 - t["kappa"][on]
    for f, mine in (("kappa", t["kappa"][on]), ("gamma1", t["g1"][on] * to_shear), ("gamma2", t["g2"][on] * to_shear)):
        assert _rms(at[f] - mine) < 3e-3 * _rms(mine), f
    # The lens equation, which the catalogue solves on the sphere.
    for x, a in (("x", "alpha_x"), ("y", "alpha_y")):
        moved = t[f"{x}_obs"][on] - t[f"{x}_true"][on]
        assert _rms(moved - at[a]) < 3e-3 * _rms(moved), x
    np.testing.assert_allclose(shapes.compose_ellipticity(t["e1_int"], t["e2_int"], t["g1"], t["g2"]), (t["e1"], t["e2"]), atol=1e-12)
    np.testing.assert_allclose(t["flux"], t["flux_true"] * t["mu"][:, None], rtol=1e-12)


def test_table_axes_do_not_depend_on_the_catalogue_convention(small_lightcone, catalog):  # noqa: F811
    healpix = sources.patch_catalog(_sample(small_lightcone, spin2="HEALPix", shape_noise=False), RA0, DEC0)
    iau = sources.patch_catalog(_sample(small_lightcone, spin2="IAU", shape_noise=False), RA0, DEC0)
    for k in ("g1", "g2", "e1_int", "e2_int", "e1", "e2"):
        np.testing.assert_allclose(healpix[k], iau[k], atol=1e-14)


def test_one_layer_limit(patch, small_lightcone):  # noqa: F811
    """One shell gives that shell's layer, which is what `lens_galaxies` gives galaxies at its `zeff`."""
    lc, s = small_lightcone, 2
    one = sources.flat_patch(
        lc["kappa_alm"][s : s + 1], lc["shells"][s : s + 1], RA0, DEC0, SHAPE, SCALE, deltas=lc["deltas"][s : s + 1]
    )
    for f in ("delta_shells", *FIELDS):
        np.testing.assert_array_equal(one[f][0], patch[f][s])
    x, y = (patch[f"origin_{c}_arcsec"] + SCALE * np.array(i) for c, i in (("x", [0, 35, 70]), ("y", [0, 30, 60])))
    ra, dec = sources._gnomonic_deproject_west_north(x * sources._ARCSEC, y * sources._ARCSEC, RA0, DEC0)
    lensed = clustering.lens_galaxies(ra, dec, np.full(3, lc["shells"][s].zeff), lc["kappa_alm"], lc["shells"], deflect=False)
    nodes = (0, [0, 30, 60], [0, 35, 70])
    np.testing.assert_allclose(lensed.kappa, one["kappa"][nodes], atol=1e-8)
    np.testing.assert_allclose(np.hypot(lensed.gamma1, lensed.gamma2), np.hypot(one["gamma1"], one["gamma2"])[nodes], atol=1e-8)
    # At the centre the axes of the patch are west and north.
    np.testing.assert_allclose([lensed.gamma1[1], lensed.gamma2[1]], [one["gamma1"][0, 30, 35], one["gamma2"][0, 30, 35]], atol=1e-8)


@pytest.mark.parametrize("spin2", ["IAU", "HEALPix"])
@pytest.mark.parametrize("reduced_shear", [True, False])
def test_truth_catalog_holds_unlensed_galaxies_and_their_shear(small_lightcone, spin2, reduced_shear):  # noqa: F811
    cat = _sample(small_lightcone, spin2=spin2, reduced_shear=reduced_shear)
    truth = sources.truth_catalog(cat, bands=("r",))
    assert truth.metadata.spin2 is Spin2Convention.parse(spin2)
    np.testing.assert_array_equal(truth["ra"], cat.ra)
    np.testing.assert_array_equal(truth["dec"], cat.dec)
    np.testing.assert_allclose(truth["flux_r"], cat.flux_true[:, 0], rtol=1e-6)
    np.testing.assert_allclose(truth["hlr"], cat.hlr_true, rtol=1e-6)
    np.testing.assert_allclose(truth["sersic_n"], cat.sersic_n, rtol=1e-6)
    np.testing.assert_allclose(truth.magnification(), cat.magnification, rtol=1e-6)
    shear = 1.0 - truth["kappa"] if reduced_shear else 1.0
    lensed = shapes.compose_ellipticity(truth["e1_int"], truth["e2_int"], truth["gamma1"] / shear, truth["gamma2"] / shear)
    np.testing.assert_allclose(lensed, (cat.e1, cat.e2), atol=1e-6)


@pytest.mark.parametrize("renderer", ["galsim", "batched"])
def test_injection_magnifies_once(catalog, renderer):
    """The image of the truth catalogue is that of a galaxy drawn, unlensed, with the catalogue's lensed flux, size and shape."""
    pytest.importorskip("galsim")
    from narcissus.images import inject
    from test_slice1_inject import _make_synthetic_conditions

    cond, wcs = _make_synthetic_conditions(nx=128, ny=128)
    ra, dec = wcs.all_pix2world([64.0], [64.0], 1)
    kappa, g1, g2 = 0.10, np.array([0.05]), np.array([-0.03])
    mu = 1.0 / ((1.0 - kappa) ** 2 * (1.0 - g1**2 - g2**2))
    e1_int, e2_int = np.array([0.2]), np.array([0.1])
    e1, e2 = shapes.compose_ellipticity(e1_int, e2_int, g1, g2)
    one = {f.name: getattr(catalog, f.name)[:1] for f in dataclasses.fields(catalog) if isinstance(getattr(catalog, f.name), np.ndarray)}
    one |= dict(ra=ra, dec=dec, kappa=np.array([kappa]), g1=g1, g2=g2, e1_int=e1_int, e2_int=e2_int, e1=e1, e2=e2, magnification=mu)
    one |= dict(flux_true=np.array([[10.0]]), hlr_true=np.array([0.5]), sersic_n=np.array([1.0]))
    one |= dict(flux=10.0 * mu[:, None], hlr=0.5 * np.sqrt(mu))
    cat = dataclasses.replace(catalog, **one)
    none = np.zeros(1)
    seen = dataclasses.replace(cat, kappa=none, g1=none, g2=none, e1_int=e1, e2_int=e2, flux_true=cat.flux, hlr_true=cat.hlr)
    band = cond.exposures["band"][0]

    def draw(c):
        images = inject(sources.truth_catalog(c, bands=(band,)), cond, bg="synthetic", add_noise=False,
                        clip_saturation=False, renderer=renderer)
        return images.get_ccd(9000001, 0, band).science

    lensed, expected = draw(cat), draw(seen)
    assert mu[0] > 1.2
    np.testing.assert_allclose(lensed.sum(), expected.sum(), rtol=5e-3)
    np.testing.assert_allclose(lensed, expected, atol=1e-3 * expected.max())
    # Feeding it the magnified flux and size instead magnifies twice.
    twice = draw(dataclasses.replace(cat, flux_true=cat.flux, hlr_true=cat.hlr))
    np.testing.assert_allclose(twice.sum() / lensed.sum(), mu[0], rtol=1e-2)
