"""Offline Gaia HDF5/NPZ reading, binary/single star separation, and observe.pixels Gaia wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from narcissus.contracts import ObjectType, TruthCatalog
from narcissus.observe.pixels import _shapepipe_gaia_config
from narcissus.survey.surveys.stars import (
    BINARY_VETO_RATE,
    SINGLE_STAR_KEEP,
    add_gaia_bprp_noise,
    classify_gaia_stars,
    stars_as_gaia_lists_them,
    gaia_g_from_r,
    gaia_r_mag,
    read_gaia_hdf5,
    read_gaia_npz,
    write_gaia_catalogs,
    write_gaia_dr4_h5,
)


def test_gaia_g_from_r_inverts_gaia_r_mag():
    g = np.array([8.0, 14.5, 19.2, 21.0])
    bp_rp = np.array([0.3, 1.1, 2.4, np.nan])
    r = gaia_r_mag(g, bp_rp)
    np.testing.assert_allclose(gaia_g_from_r(r, bp_rp), g, rtol=1e-12)


def test_classify_gaia_stars_is_disjoint_and_matches_rates():
    rng = np.random.default_rng(42)
    mags = np.concatenate([np.full(5000, m) for m in (18.5, 19.5, 20.25, 20.75, 21.25, 21.75, 22.25)])
    is_bin, is_single = classify_gaia_stars(mags, rng)
    assert not np.any(is_bin & is_single)
    for k, (eb, es) in enumerate(zip(BINARY_VETO_RATE, SINGLE_STAR_KEEP)):
        sl = slice(k * 5000, (k + 1) * 5000)
        assert abs(is_bin[sl].mean() - eb) < 0.015
        assert abs(is_single[sl].mean() - es) < 0.025


def test_the_veto_falls_on_unresolved_pairs_first_at_the_same_rate():
    rng = np.random.default_rng(1)
    mags = np.repeat([18.5, 20.75], 100_000)
    pair = rng.random(len(mags)) < 0.02
    is_bin, _ = classify_gaia_stars(mags, rng, pair)
    bright = mags < 19
    assert is_bin[bright & pair].all() and not is_bin[~bright & ~pair].any()
    np.testing.assert_allclose([is_bin[bright].mean(), is_bin[~bright].mean()], [0.030, 0.005], rtol=0.15)


def test_gaia_lists_a_close_pair_once_and_two_near_stars_as_not_single(tmp_path: Path):
    # An isolated star, a pair of 0.2 arcsec, a pair of 1 arcsec, and one of 3 arcsec.
    np.savez(
        tmp_path / "truth.npz",
        centre=[180.0, 45.0],
        star_X=np.array([0, 100, 200, 300, 100.2, 201, 303], "f4"),
        star_Y=np.zeros(7, "f4"),
        star_MAG=np.array([18.8, 18.8, 18.8, 18.8, 18.8, 19, 19], "f4"),
        star_PAIR=np.array([-1, 4, 5, 6, 1, 2, 3]),
    )
    got = stars_as_gaia_lists_them(tmp_path / "truth.npz")
    np.testing.assert_allclose(got["mag"], [18.8, 18.8 - 2.5 * np.log10(2), 18.8, 18.8, 19, 19], atol=1e-6)
    np.testing.assert_array_equal(got["unresolved"], [0, 1, 0, 0, 0, 0])
    np.testing.assert_allclose((180 - got["ra"][1]) * np.cos(np.radians(45)) * 3600, 100.1, atol=1e-3)
    singles = np.zeros(6)
    for seed in range(20):
        bins = np.load(write_gaia_catalogs(tmp_path, **got, seed=seed)[1])
        assert set(got["ra"][[2, 4]]) <= set(bins["ra"])
        singles += np.isin(got["ra"], bins["single_ra"])
    assert singles[0] > 10 and not singles[2:].any()


def test_write_gaia_catalogs_merges_bright_stars_and_separates_singles(tmp_path: Path):
    rng = np.random.default_rng(7)
    n = 400
    ra = 138.0 + rng.uniform(-0.2, 0.2, n)
    dec = 48.5 + rng.uniform(-0.2, 0.2, n)
    mag = rng.uniform(17.5, 22.4, n)
    bp_rp = rng.uniform(0.5, 2.5, n)

    bra = np.array([138.01, 138.02])
    bdec = np.array([48.51, 48.52])
    bg = np.array([9.5, 15.2])
    bcol = np.array([0.8, 1.4])

    star_path, bin_path = write_gaia_catalogs(
        tmp_path, ra, dec, mag, bp_rp=bp_rp, bright_ra=bra, bright_dec=bdec, bright_g=bg, bright_bp_rp=bcol, seed=3, bprp_noise=False
    )
    stars = np.load(star_path)
    bins = np.load(bin_path)
    assert set(stars.files) == {"ra", "dec", "phot_g_mean_mag", "bp_rp"}
    assert set(bins.files) == {"ra", "dec", "single_ra", "single_dec"}
    assert (stars["phot_g_mean_mag"] <= 17.5).sum() == 2 + (gaia_g_from_r(mag, bp_rp) <= 17.5).sum()
    assert (stars["phot_g_mean_mag"] <= 10.8).sum() == 1
    assert len(stars["ra"]) == 2 + int((gaia_g_from_r(mag, bp_rp) < 21.0).sum())
    np.testing.assert_allclose(gaia_r_mag(stars["phot_g_mean_mag"][2:], stars["bp_rp"][2:]), mag[gaia_g_from_r(mag, bp_rp) < 21.0])
    # Binaries should be a tiny fraction (~1%), singles much larger (~50-70% over 17.5-22.4)
    assert len(bins["ra"]) < 0.05 * n
    assert len(bins["single_ra"]) > 0.30 * n


@pytest.mark.parametrize("with_footprint", [True, False])
def test_read_gaia_hdf5_reads_both_schemas_and_propagates_pm(tmp_path: Path, with_footprint: bool):
    h5py = pytest.importorskip("h5py")
    try:
        import hpgeom

        ang2pix = lambda nside, ra, dec: hpgeom.angle_to_pixel(nside, ra, dec, nest=True)
    except ImportError:
        hp = pytest.importorskip("healpy")
        ang2pix = lambda nside, ra, dec: hp.ang2pix(nside, ra, dec, nest=True, lonlat=True)

    nside = 64
    ra = np.array([137.50, 137.51, 137.52, 250.0])
    dec = np.array([48.50, 48.50, 48.50, 40.0])
    g = np.array([10.0, 16.0, 20.0, 12.0], dtype=np.float32)
    bp_rp = np.array([0.7, 1.2, 1.8, 1.0], dtype=np.float32)
    pmra = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pmdec = np.array([1000.0, 0.0, 0.0, 0.0], dtype=np.float32)

    pix = ang2pix(nside, ra, dec)
    order = np.argsort(pix, kind="stable")
    offsets = np.searchsorted(pix[order], np.arange(12 * nside**2 + 1, dtype=np.int64))
    path = tmp_path / "gaia.h5"
    with h5py.File(path, "w") as h:
        h.attrs["healpix_nside"] = nside
        h.attrs["ref_epoch"] = 2017.5
        h["hpx6_offsets"] = offsets
        if with_footprint:
            h["footprint_pix6"] = np.unique(pix)
        for name, arr in dict(ra=ra, dec=dec, phot_g_mean_mag=g, bp_rp=bp_rp, pmra=pmra, pmdec=pmdec).items():
            h[name] = arr[order]

    got = read_gaia_hdf5(path, 137.49, 137.53, 48.49, 48.51, g_max=19.0, epoch=2020.0)
    assert len(got["ra"]) == 2
    idx = np.argsort(got["phot_g_mean_mag"])
    np.testing.assert_allclose(got["dec"][idx[0]], 48.50 + 2.5 / 3600.0, atol=1e-9)
    np.testing.assert_allclose(got["phot_g_mean_mag"][idx], [10.0, 16.0], rtol=1e-6)

    with pytest.raises(ValueError, match="does not cover"):
        read_gaia_hdf5(path, 10.0, 10.5, 20.0, 20.5)


def test_read_gaia_npz_accepts_star_prefixed_columns(tmp_path: Path):
    path = tmp_path / "bright.npz"
    np.savez(path, star_ra=[137.5, 139.0], star_dec=[48.5, 48.5], phot_g_mean_mag=[10.0, 15.0], bp_rp=[0.8, 1.3])
    got = read_gaia_npz(path, 137.0, 138.0, 48.0, 49.0, g_max=19.0)
    assert len(got["ra"]) == 1 and got["phot_g_mean_mag"][0] == 10.0


def test_observe_pixels_populates_gaia_cats_and_respects_overrides(tmp_path: Path):
    truth = TruthCatalog.from_dict(
        dict(
            ra=np.array([138.0, 138.01, 138.02]),
            dec=np.array([48.5, 48.51, 48.52]),
            mag=np.array([22.0, 19.0, 21.5]),
            z_true=np.array([0.5, 0.0, 0.0]),
            hlr=np.array([0.4, 0.0, 0.0]),
            sersic_n=np.array([1.0, 1.0, 1.0]),
            e_int=np.zeros((3, 2)),
            gamma=np.zeros((3, 2)),
            object_type=np.array([int(ObjectType.GALAXY), int(ObjectType.STAR), int(ObjectType.STAR)]),
        ),
        band="cfis_megacam_r",
    )
    bright = dict(star_ra=np.array([138.05]), star_dec=np.array([48.55]), phot_g_mean_mag=np.array([10.0]))
    cfg = _shapepipe_gaia_config({"machine": "candide"}, tmp_path, truth, "cfis_megacam_r", bright, seed=1)
    assert Path(cfg["gaia_star_cat"]).is_file()
    assert Path(cfg["gaia_binary_cat"]).is_file()
    stars = np.load(cfg["gaia_star_cat"])
    assert (stars["phot_g_mean_mag"] <= 10.8).sum() == 1
    assert len(stars["ra"]) == 2  # 1 bright (G=10) + 1 faint star < 21 (r=19)
    bins = np.load(cfg["gaia_binary_cat"])
    assert {"ra", "dec", "single_ra", "single_dec"} <= set(bins.files)

    # Explicit overrides are preserved untouched
    custom = _shapepipe_gaia_config(
        {"gaia_star_cat": "/custom/s.npz", "gaia_binary_cat": "/custom/b.npz"},
        tmp_path, truth, "cfis_megacam_r", bright, seed=1,
    )
    assert custom["gaia_star_cat"] == "/custom/s.npz" and custom["gaia_binary_cat"] == "/custom/b.npz"


def test_write_gaia_dr4_h5_matches_schema_and_excludes_faint_stars(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(11)
    n = 300
    ra = 138.0 + rng.uniform(-0.2, 0.2, n)
    dec = 48.5 + rng.uniform(-0.2, 0.2, n)
    mag = rng.uniform(17.5, 22.4, n)
    bp_rp = rng.uniform(0.6, 2.5, n)

    out = write_gaia_dr4_h5(
        tmp_path / "gaia_dr4.h5",
        ra,
        dec,
        mag,
        bp_rp=bp_rp,
        bright_ra=np.array([138.01]),
        bright_dec=np.array([48.51]),
        bright_g=np.array([11.0]),
        bright_bp_rp=np.array([1.0]),
        seed=5,
    )
    with h5py.File(out, "r") as h:
        assert h.attrs["healpix_nside"] == 64
        assert h.attrs["ref_epoch"] == 2017.5
        required = {"ra", "dec", "phot_g_mean_mag", "bp_rp", "pmra", "pmdec", "sep2_arcsec", "veto_cut_a", "blended", "nss_flags", "hpx6_offsets", "footprint_pix6"}
        assert required <= set(h.keys())
        g = h["phot_g_mean_mag"][:]
        assert np.all(g < 21.0)
        assert len(g) == 1 + int((gaia_g_from_r(mag, bp_rp) < 21.0).sum())
        assert int(h["hpx6_offsets"][-1]) == len(g)
        assert np.all(h["nss_flags"][:] == 0)

    got = read_gaia_hdf5(out, 137.7, 138.3, 48.2, 48.8, g_max=19.0, epoch=2020.0)
    assert len(got["ra"]) >= 1
    assert np.isclose(got["phot_g_mean_mag"].min(), 11.0, atol=1e-4)


def test_add_gaia_bprp_noise_scales_with_g_and_adds_missing():
    rng = np.random.default_rng(7)
    g_br = np.full(5000, 17.5)
    g_ft = np.full(5000, 20.5)
    col = np.full(5000, 1.5)
    c_br = add_gaia_bprp_noise(g_br, col, rng)
    c_ft = add_gaia_bprp_noise(g_ft, col, rng)
    assert 0.005 < np.isnan(c_br).mean() < 0.03
    assert 0.015 < np.isnan(c_ft).mean() < 0.06
    assert 0.008 < np.nanstd(c_br - col) < 0.025
    assert 0.15 < np.nanstd(c_ft - col) < 0.40
