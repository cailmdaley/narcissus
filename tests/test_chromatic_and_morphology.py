"""Tests for MegaCam chromatic PSF distortions, stellar bp_rp locus, and bulge+disk morphology."""

import galsim
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.stats import ks_2samp

from tael import colour_term

from narcissus.galaxies.shapes import compose_ellipticity
from narcissus.images.chip import ChipDrawer
from narcissus.images.five_band import draw_coadd, draw_r, truth
from narcissus.images.morphology import (
    BULGE_DISK_COLOR_OFFSETS,
    band_bulge_fraction,
    bulge_disk_parameters,
)
from narcissus.images.psf.chromatic import (
    chip_psf_moments,
    megacam_chromatic_distortion,
    star_bp_rp_from_bln,
    star_spectral_moments,
    subaru_growth,
)


def _megacam_header(top: bool) -> fits.Header:
    """Minimal MegaCam CCD WCS header for a bottom (unrotated) or top (180-deg rotated) CCD."""
    s = 1.0 if top else -1.0  # CD1_1 > 0 on top CCDs, < 0 on bottom CCDs
    pix_deg = 0.187 / 3600.0
    h = fits.Header()
    h["NAXIS"] = 2
    h["NAXIS1"] = 2048
    h["NAXIS2"] = 4612
    h["CTYPE1"] = "RA---TAN"
    h["CTYPE2"] = "DEC--TAN"
    h["CRVAL1"] = 180.0
    h["CRVAL2"] = 35.0
    h["CRPIX1"] = 1024.0
    h["CRPIX2"] = 2306.0
    h["CD1_1"] = s * pix_deg
    h["CD1_2"] = 0.0
    h["CD2_1"] = 0.0
    h["CD2_2"] = -s * pix_deg
    h["HA"] = "-2:00:00"
    h["DEC"] = "35:00:00"
    h["AIRMASS"] = 1.30
    return h


def _hsm_pixel(stamp: np.ndarray) -> tuple[float, float, float]:
    """Pixel-frame HSM adaptive moments (g1, g2, T_pix2)."""
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.asarray(stamp, dtype=np.float64), scale=1.0))
    return float(m.observed_shape.g1), float(m.observed_shape.g2), float(2.0 * m.moments_sigma**2)


def test_megacam_chromatic_distortion_matches_focal_plane_moments():
    """Drawn star moments in ShapePipe's focal-plane frame match the chromatic model on both top and bottom CCDs."""
    psf = galsim.Moffat(beta=3.5, fwhm=0.70).drawImage(nx=51, ny=51, scale=0.187, method="no_pixel", dtype=float).array
    psf /= psf.sum()
    basis = psf[None]
    frame = (1024.0, 1024.0, 2306.0, 2306.0)
    t_psf = chip_psf_moments(psf, pixel_scale=0.187)[2]
    _, _, t_pix = _hsm_pixel(psf)
    np.testing.assert_allclose(t_psf, t_pix * 0.187**2, rtol=1e-2)

    b_vals = np.array([colour_term.MEAN_STAR_BLN_644, 0.015, -0.010])
    v_vals = np.array([colour_term.MEAN_STAR_VDCR, 50.0e-4, 44.0e-4])
    x = np.array([500.0, 1000.0, 1500.0])
    y = np.array([1500.0, 2300.0, 3100.0])

    for ccd, top in ((22, False), (4, True)):
        hdr = _megacam_header(top=top)
        geom = colour_term.exposure_geometry_from_header(hdr)
        assert geom["tan2_z"] > 0.5 and abs(geom["dcr_u1"]) + abs(geom["dcr_u2"]) > 0.5
        dist = megacam_chromatic_distortion(b_vals, v_vals, ccd, x, y, geom, t_psf)
        drawer = ChipDrawer(hdr, basis, frame)
        canvas = np.zeros((4612, 2048), dtype=np.float64)
        drawer.add(canvas, x, y, np.full(3, 1e4), np.zeros(3, dtype=int), distortion=dist)

        moments_fp = []
        for xi, yi in zip(x, y):
            ix, iy = int(round(xi)) - 1, int(round(yi)) - 1
            cut = canvas[iy - 25 : iy + 26, ix - 25 : ix + 26]
            if top:
                cut = cut[::-1, ::-1]  # MegaCam sky-aligned focal plane (+west, +north)
            moments_fp.append(_hsm_pixel(cut))
        m = np.array(moments_fp)
        dg1_fp = m[:, 0] - m[0, 0]
        dg2_fp = m[:, 1] - m[0, 1]
        dln_t = np.log(m[:, 2] / m[0, 2])

        # Focal-plane (+west, +north) shifts match (+dg1_sky, +dg2_sky, ln(1 + dT/T)) directly.
        np.testing.assert_allclose(dg1_fp, dist[:, 0], atol=2e-4)
        np.testing.assert_allclose(dg2_fp, dist[:, 1], atol=2e-4)
        np.testing.assert_allclose(dln_t, np.log1p(dist[:, 2]), atol=5e-4)
        # Bluer star (b_ln > ref) must be LARGER in seeing (p_see > 0) and vice versa.
        assert dln_t[1] > 0.008 and dln_t[2] < -0.008


def test_megacam_chromatic_distortion_seeing_dilution_g_psf():
    """The PSF's own ellipticity falls by as much as color broadens the PSF: ``dg = -g_psf * dlnT`` at the mean refraction."""
    ellip_psf = (
        galsim.Moffat(beta=3.5, fwhm=0.70)
        .shear(g1=0.05, g2=-0.03)
        .drawImage(nx=51, ny=51, scale=0.187, method="no_pixel", dtype=float)
        .array
    )
    ellip_psf /= ellip_psf.sum()
    g1, g2, t_psf = chip_psf_moments(ellip_psf, pixel_scale=0.187)
    np.testing.assert_allclose([g1, g2], [0.05, -0.03], atol=1e-3)

    hdr = _megacam_header(top=False)
    geom = colour_term.exposure_geometry_from_header(hdr)
    b_vals = np.array([colour_term.MEAN_STAR_BLN_644, 0.015, -0.010])
    v_vals = np.full(3, colour_term.MEAN_STAR_VDCR)
    x = np.array([500.0, 1000.0, 1500.0])
    y = np.array([1500.0, 2300.0, 3100.0])

    d0 = megacam_chromatic_distortion(b_vals, v_vals, 22, x, y, geom, t_psf)
    dg = megacam_chromatic_distortion(b_vals, v_vals, 22, x, y, geom, t_psf, g_psf=np.array([g1, g2]))
    dlnt = np.log1p(d0[:, 2])
    np.testing.assert_allclose(dg[:, 0] - d0[:, 0], -g1 * dlnt, atol=1e-12)
    np.testing.assert_allclose(dg[:, 1] - d0[:, 1], -g2 * dlnt, atol=1e-12)
    np.testing.assert_allclose(dg[:, 2], d0[:, 2], atol=1e-12)


def test_star_spectral_moments_and_bp_rp_monotonic():
    gr = np.array([0.0, 0.5, 1.0, 1.4, 1.7])
    ri = np.array([-0.1, 0.15, 0.35, 0.80, 1.50])
    b_ln, v_dcr = star_spectral_moments(r_i=ri, g_r=gr)
    bp_rp = star_bp_rp_from_bln(b_ln)
    assert np.all(np.diff(b_ln) < 0)  # redder stars have lower b_ln
    assert np.all(np.diff(bp_rp) > 0)  # redder stars have larger BP - RP
    assert np.all((v_dcr > 40e-4) & (v_dcr < 52e-4))


def test_star_bp_rp_from_bln_roundtrips_2d_desi_table():
    """Inverting the 2D DESI (BP - RP, r) -> b_ln table recovers exact b_ln under bilinear forward lookup."""
    rng = np.random.default_rng(11)
    mag_r = rng.uniform(18.3, 20.75, 200)
    b_in = rng.uniform(-0.011, 0.010, 200)
    bp_rp = star_bp_rp_from_bln(b_in, mag_r=mag_r)
    assert np.all((bp_rp >= 0.0) & (bp_rp <= 4.0))

    # Exact ShapePipe bilinear forward lookup in (GAIA_BPRP_KNOTS, GAIA_MAG_KNOTS).
    bprp_knots = colour_term.GAIA_BPRP_KNOTS
    mag_knots = colour_term.GAIA_MAG_KNOTS
    table = colour_term.GAIA_BPRP_MAG_BLN
    r_idx = np.clip(np.interp(mag_r, mag_knots, np.arange(len(mag_knots))), 0.0, len(mag_knots) - 1.0)
    r_lo = np.minimum(r_idx.astype(np.int64), len(mag_knots) - 2)
    r_f = r_idx - r_lo
    c_idx = np.clip(np.interp(bp_rp, bprp_knots, np.arange(len(bprp_knots))), 0.0, len(bprp_knots) - 1.0)
    c_lo = np.minimum(c_idx.astype(np.int64), len(bprp_knots) - 2)
    c_f = c_idx - c_lo
    b_lo = (1.0 - c_f) * table[c_lo, r_lo] + c_f * table[c_lo + 1, r_lo]
    b_hi = (1.0 - c_f) * table[c_lo, r_lo + 1] + c_f * table[c_lo + 1, r_lo + 1]
    b_rec = (1.0 - r_f) * b_lo + r_f * b_hi
    np.testing.assert_allclose(b_rec, b_in, atol=1e-12)

    # On the faint Eddington-biased tail (r = 21.1), inversion stays on the monotonic physical branch (BP - RP <= 2.45).
    bp_faint = star_bp_rp_from_bln(np.array([0.008, 0.0, -0.010, -0.015]), mag_r=np.full(4, 21.1118))
    assert np.all(np.diff(bp_faint) >= 0.0)
    assert bp_faint[-1] <= 2.45 + 1e-12


def test_bulge_disk_conserves_flux_size_and_shear():
    rng = np.random.default_rng(7)
    n_obj = 200
    hlr = rng.uniform(0.2, 1.5, n_obj)
    n_sersic = rng.uniform(0.5, 5.0, n_obj)
    q = rng.uniform(0.2, 1.0, n_obj)
    pa = rng.uniform(0.0, 180.0, n_obj)

    bd = bulge_disk_parameters(hlr, n_sersic, q, pa)
    fr = bd["bulge_frac_r"]
    # Exact r-band area preservation: f_r * hlr_b^2 + (1 - f_r) * hlr_d^2 = hlr^2
    np.testing.assert_allclose(fr * bd["bulge_hlr"] ** 2 + (1.0 - fr) * bd["disk_hlr"] ** 2, hlr**2, rtol=1e-12)
    assert np.all(bd["bulge_hlr"] < bd["disk_hlr"])
    # Bulge is at least as round as the disk, and r-band second-moment ellipticity matches catalog e.
    eb = np.hypot(bd["bulge_e1"], bd["bulge_e2"])
    ed = np.hypot(bd["disk_e1"], bd["disk_e2"])
    ec = (1.0 - q) / (1.0 + q)
    assert np.all(eb <= ed + 1e-12)
    w_b = fr * 0.25 / (fr * 0.25 + (1.0 - fr))
    unclipped = ed < 0.93 - 1e-12
    assert np.any(unclipped)
    np.testing.assert_allclose((w_b * eb + (1.0 - w_b) * ed)[unclipped], ec[unclipped], atol=1e-12)
    assert np.all(w_b * eb + (1.0 - w_b) * ed <= ec + 1e-12)
    # High-n ellipticals (n >= 4) are pure spheroids preserving HLR, n, and catalog ellipticity.
    sph = bulge_disk_parameters(np.array([0.4, 0.8]), np.array([4.0, 5.8]), np.array([0.7, 0.5]), np.array([20.0, 65.0]))
    np.testing.assert_allclose(sph["bulge_frac_r"], 1.0)
    np.testing.assert_allclose(sph["bulge_hlr"], [0.4, 0.8])
    np.testing.assert_allclose(sph["bulge_n"], [4.0, 5.8])
    np.testing.assert_allclose(np.hypot(sph["bulge_e1"], sph["bulge_e2"]), (1.0 - np.array([0.7, 0.5])) / (1.0 + np.array([0.7, 0.5])))

    # Band bulge fraction increases monotonically from u -> g -> r -> i -> z
    fracs = [band_bulge_fraction(fr, b, BULGE_DISK_COLOR_OFFSETS) for b in ("u", "g", "r", "i", "z")]
    for a, b in zip(fracs, fracs[1:]):
        assert np.all(b >= a)
    np.testing.assert_allclose(fracs[2], fr)

    # Möbius shear matches GalSim Shear composition
    g1_s, g2_s = 0.025, -0.015
    e1_out, e2_out = compose_ellipticity(bd["bulge_e1"][:10], bd["bulge_e2"][:10], g1_s, g2_s)
    for i in range(10):
        ref = galsim.Shear(g1=g1_s, g2=g2_s) + galsim.Shear(g1=float(bd["bulge_e1"][i]), g2=float(bd["bulge_e2"][i]))
        np.testing.assert_allclose([e1_out[i], e2_out[i]], [ref.g1, ref.g2], atol=1e-12)


def test_shapes_follow_color_only_where_stars_and_galaxies_have_one():
    star_only = {"star_B_LN": np.zeros(3), "star_V_DCR": np.zeros(3)}
    gal_only = {"gal_B_LN": np.zeros(3), "gal_V_DCR": np.zeros(3)}
    both = star_only | gal_only
    assert not draw_r.should_apply_chromatic({})
    assert not draw_r.should_apply_chromatic(star_only)
    assert not draw_r.should_apply_chromatic(gal_only)
    assert draw_r.should_apply_chromatic(both)
    assert not draw_r.should_apply_chromatic(both, achromatic=True)


def test_displaced_wcs_moves_the_whole_image_by_the_asked_rms():
    header = fits.Header([
        ("NAXIS", 2), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 180.0), ("CRVAL2", 40.0), ("CRPIX1", 500.5), ("CRPIX2", 500.5),
        ("CD1_1", -0.187 / 3600), ("CD1_2", 0.0), ("CD2_1", 0.0), ("CD2_2", 0.187 / 3600),
    ])
    sky = WCS(header).all_pix2world([[10.0, 20.0], [900.0, 700.0]], 0)
    moved = np.array([draw_r.displaced_wcs(header, 30.0, [1, k]).all_world2pix(sky, 0) for k in range(2000)]) - [[10.0, 20.0], [900.0, 700.0]]
    np.testing.assert_allclose(moved[:, 0], moved[:, 1], atol=1e-6)
    np.testing.assert_allclose(187.0 * moved[:, 0].std(0), 30.0, rtol=0.05)
    np.testing.assert_allclose(draw_r.displaced_wcs(header, 0.0, [1]).all_world2pix(sky, 0), [[10.0, 20.0], [900.0, 700.0]], atol=1e-6)


def test_stars_without_colors_follow_the_field_of_their_density(tmp_path):
    rng = np.random.default_rng(123)
    sparse, dense = rng.uniform(18.0, 25.5, 500), rng.uniform(17.5, 22.0, 5000)  # over 10 square degrees
    np.savez(tmp_path / "stars.npz", sparse=sparse, dense=dense)
    for field, mags in (("sparse", sparse), ("dense", dense)):
        cfg = {"star_magnitudes": str(tmp_path / "stars.npz"), "star_density": len(mags) / 10}
        name, stars = truth.sample_stars(cfg, 20_000, rng)
        assert name == field and set(stars) == {"MAG"}
        assert ks_2samp(stars["MAG"], mags).pvalue > 1e-4


# @sc [decision:images_and_psf.star_colors]
def test_stars_take_whole_sets_of_colors_from_real_stars_of_their_magnitude():
    rng = np.random.default_rng(7)
    r = np.sort(rng.uniform(17.5, 22.0, 50_000))
    red = rng.uniform(size=len(r)) < (r - 17.5) / 9  # half of the faintest are red
    table = {"star_r": r, "star_ur": 2.0 + red, "star_gr": 0.4 + red, "star_ri": 0.1 + red, "star_rz": 0.2 + 2.0 * red}
    table["star_locus_external_tie"] = np.array(True)
    mag = rng.uniform(17.5, 25.0, 100_000)
    out = truth.like_real_stars(mag, table, rng)
    is_red = mag - out["i"] > 0.6
    np.testing.assert_allclose(mag - out["z"], 0.2 + 2.0 * is_red, atol=1e-9)
    np.testing.assert_allclose(out["g"] - mag, 0.4 + is_red, atol=1e-9)
    for lo, hi, share in ((18, 19, 1 / 9), (20, 21, 3 / 9), (22.1, 25, 0.5)):
        np.testing.assert_allclose(is_red[(mag > lo) & (mag < hi)].mean(), share, atol=0.05)


def test_no_real_star_lends_its_colors_to_more_than_its_share_of_the_faint_stars():
    rng = np.random.default_rng(4)
    n = 20_000
    table = {"star_r": np.append(np.sort(rng.uniform(17.5, 22.0, n - 1)), 24.5)}  # one stray far beyond the others
    table |= {k: rng.normal(size=n) for k in ("star_ur", "star_gr", "star_ri", "star_rz")}
    mag = rng.uniform(17.0, 26.0, 200_000)
    color = truth.like_real_stars(mag, table, rng)["g"] - mag
    for lo in range(17, 26):
        _, times = np.unique(color[(mag > lo) & (mag < lo + 1)].round(9), return_counts=True)
        assert times.max() < 5 * times.sum() / truth.STAR_COLOR_NEIGHBORS


def test_close_pairs_keep_the_light_and_its_center_and_follow_gaia_s_rate():
    rng = np.random.default_rng(5)
    n = 400_000
    x, y = rng.uniform(-3000, 3000, (2, n))
    stars = {"MAG": rng.uniform(18, 25, n), "MAG_z": rng.uniform(18, 25, n), "B_LN": rng.normal(size=n)}
    px, py, out = truth.split_into_pairs(x.copy(), y.copy(), stars, rng)
    a = np.flatnonzero(out["PAIR"][:n] >= 0)
    b = out["PAIR"][a]
    np.testing.assert_array_equal(out["PAIR"][b], a)
    np.testing.assert_array_equal(b, np.arange(n, len(px)))
    for k in ("MAG", "MAG_z"):
        fa, fb = 10 ** (-0.4 * out[k][a]), 10 ** (-0.4 * out[k][b])
        np.testing.assert_allclose(fa + fb, 10 ** (-0.4 * stars[k][a]))
        np.testing.assert_allclose((fa * px[a] + fb * px[b]) / (fa + fb), x[a], atol=1e-9)
        np.testing.assert_allclose((fa * py[a] + fb * py[b]) / (fa + fb), y[a], atol=1e-9)
    single = out["PAIR"][:n] < 0
    np.testing.assert_array_equal(px[:n][single], x[single])
    # Gaia DR4's pairs per star, magnitude and ln(separation), at 0.42 to 0.6, 0.85 to 1.2, and 1.7 to 2.4 arcsec.
    sep, dmag = np.hypot(px[a] - px[b], py[a] - py[b]), out["MAG"][b] - out["MAG"][a]
    assert sep.min() > 0.149 and sep.max() < 3.001 and dmag.min() > -1e-9 and dmag.max() < 3 + 1e-9
    for lo, hi, rate in ((0.42, 0.6, 0.0045), (0.85, 1.2, 0.0035), (1.7, 2.4, 0.0028)):
        np.testing.assert_allclose(((sep > lo) & (sep < hi)).mean() * len(a) / n / 3 / np.log(hi / lo), rate, rtol=0.1)


def test_milky_way_dust_agrees_with_shapepipe():
    """Narcissus's own extinction and spectral-moment shifts match the constants ShapePipe corrects the dust with."""
    from shapepipe.modules.tractor_package.constants import EXT_COEFF

    extinction, shifts = truth.milky_way_dust(0.15)
    for band, a in extinction.items():
        np.testing.assert_allclose(a / 0.15, EXT_COEFF[band], rtol=0.07)
    assert abs(shifts["B_LN"] - 0.15 * colour_term.MW_DUST_DBLN_PER_EBV) < 1e-4
    assert abs(shifts["V_DCR"] - 0.15 * colour_term.MW_DUST_DVDCR_PER_EBV) < 4e-5
    assert abs(shifts["B_LN_HSC_G"] - 0.15 * colour_term.MW_DUST_DBLN_HSC_G_PER_EBV) < 3e-4


def test_bulge_disk_preserves_catalog_ellipticity_for_single_component():
    """With bulge+disk columns present, gal_G1/G2 keep exact catalog ellipticity while disk lives in gal_DISK_G*."""
    rng = np.random.default_rng(42)
    n = 30
    x = rng.uniform(-100.0, 100.0, n)
    y = rng.uniform(-100.0, 100.0, n)
    mag = rng.uniform(20.0, 25.0, n)
    z = rng.uniform(0.1, 1.5, n)
    hlr = rng.uniform(0.3, 1.0, n)
    sersic_n = np.full(n, 2.5)
    q = np.full(n, 0.7)
    pa = rng.uniform(0.0, 180.0, n)
    e = (1.0 - q) / (1.0 + q)
    e1_cat, e2_cat = e * np.cos(np.radians(2.0 * pa)), e * np.sin(np.radians(2.0 * pa))
    bd = bulge_disk_parameters(hlr, sersic_n, q, pa)
    # Confirm disk ellipticity genuinely differs from catalog ellipticity at q=0.7, n=2.5
    assert np.all(np.hypot(bd["disk_e1"], bd["disk_e2"]) > np.hypot(e1_cat, e2_cat) + 0.015)

    flux = 10.0 ** (-0.4 * (mag - 30.0))
    for make_arms in (truth.quarter_turns, truth.slices, truth.shears):
        _, cols, layers, arms = make_arms(
            x, y, e1_cat, e2_cat, flux, mag, z,
            disk=(bd["disk_e1"], bd["disk_e2"]), bulge=(bd["bulge_e1"], bd["bulge_e2"]),
        )
        truth_dict = dict(
            gal_X0=x, gal_Y0=y, gal_MAG=mag, gal_G1=e1_cat, gal_G2=e2_cat,
            gal_DISK_G1=bd["disk_e1"], gal_DISK_G2=bd["disk_e2"],
            gal_BG1=bd["bulge_e1"], gal_BG2=bd["bulge_e2"],
        ) | {f"gal_{k}": v for k, v in cols.items()}

        if make_arms is truth.quarter_turns:
            np.testing.assert_allclose(truth_dict["gal_G1_90"], -e1_cat)
            np.testing.assert_allclose(truth_dict["gal_DISK_G1_90"], -bd["disk_e1"])
            np.testing.assert_allclose(truth_dict["gal_BG1_90"], -bd["bulge_e1"])
        elif make_arms is truth.shears:
            g1_cat_p, g2_cat_p = compose_ellipticity(e1_cat, e2_cat, truth.SHEAR, 0.0)
            g1_d_p, g2_d_p = compose_ellipticity(bd["disk_e1"], bd["disk_e2"], truth.SHEAR, 0.0)
            g1_b_p, g2_b_p = compose_ellipticity(bd["bulge_e1"], bd["bulge_e2"], truth.SHEAR, 0.0)
            np.testing.assert_allclose(truth_dict["gal_G1_1p2z"], g1_cat_p)
            np.testing.assert_allclose(truth_dict["gal_G2_1p2z"], g2_cat_p)
            np.testing.assert_allclose(truth_dict["gal_DISK_G1_1p2z"], g1_d_p)
            np.testing.assert_allclose(truth_dict["gal_DISK_G2_1p2z"], g2_d_p)
            np.testing.assert_allclose(truth_dict["gal_BG1_1p2z"], g1_b_p)
            np.testing.assert_allclose(truth_dict["gal_BG2_1p2z"], g2_b_p)
        else:
            g1_cat_p, g2_cat_p = compose_ellipticity(e1_cat, e2_cat, truth.SHEAR, truth.SHEAR)
            g1_d_p, g2_d_p = compose_ellipticity(bd["disk_e1"], bd["disk_e2"], truth.SHEAR, truth.SHEAR)
            np.testing.assert_allclose(truth_dict["gal_G1_p"], g1_cat_p)
            np.testing.assert_allclose(truth_dict["gal_DISK_G1_p"], g1_d_p)


def test_like_deep_colors_uses_faint_bin():
    """Galaxies at r = 25.5 to 27 draw from the 25.5 to 30 color bin instead of clipping below 25.5."""
    # Build a synthetic table with distinct colors in r < 25.5 vs r >= 25.5.
    n_t = 40
    table = dict(
        col_r=np.concatenate([np.full(n_t, 25.0), np.full(n_t, 26.0)]),
        col_z=np.full(2 * n_t, 0.9),
        col_ur=np.concatenate([np.full(n_t, 1.0), np.full(n_t, 2.0)]),
        col_gr=np.concatenate([np.full(n_t, 0.5), np.full(n_t, 1.5)]),
        col_ri=np.concatenate([np.full(n_t, 0.3), np.full(n_t, 0.8)]),
        col_rz=np.concatenate([np.full(n_t, 0.6), np.full(n_t, 1.2)]),
        col_bln=np.zeros(2 * n_t),
        col_vdcr=np.full(2 * n_t, 47e-4),
    )
    out = truth.like_deep_colors(
        np.array([25.1, 26.2]), np.array([0.9, 0.9]), np.array([1.0, 1.0]), table, np.random.default_rng(0)
    )
    np.testing.assert_allclose(out["MAG_g"] - np.array([25.1, 26.2]) + truth.COLOR_DRIFT["g"][-1], [0.5, 1.5], atol=1e-5)


def test_like_deep_colors_ties_size_to_color_and_leaves_the_rest():
    """At z = 1.4 redder galaxies of the same index are larger; color with index and the colors themselves stay."""
    rng = np.random.default_rng(1)
    n_t, n_g = 5000, 20000
    gr = rng.normal(0.6, 0.3, n_t)
    table = {k: np.zeros(n_t) for k in ("col_ur", "col_ri", "col_rz", "col_bln", "col_vdcr")}
    table |= dict(col_r=np.full(n_t, 24.0), col_z=np.full(n_t, 1.4), col_gr=gr)
    mag, z = np.full(n_g, 24.0), np.full(n_g, 1.4)
    score_n, score_rest = rng.normal(size=(2, n_g))
    index, hlr = np.exp(0.5 * score_n), np.exp(0.4 * (0.6 * score_n + 0.8 * score_rest))
    color = {}
    for name, size in {"without": None, "with": hlr}.items():
        color[name] = truth.like_deep_colors(mag, z, index, table, np.random.default_rng(0), size)["MAG_g"] - mag
        color[name] += np.interp(24.0, truth.COLOR_DRIFT_R, truth.COLOR_DRIFT["g"])
        assert abs(np.corrcoef(color[name], score_n)[0, 1] - truth.COLOR_MORPH_RHO) < 0.02
        assert abs(color[name].mean() - gr.mean()) < 0.01 and abs(color[name].std() - gr.std()) < 0.01
    expected = truth.COLOR_SIZE_RHO[7] * np.sqrt(1 - truth.COLOR_MORPH_RHO**2)
    assert abs(np.corrcoef(color["without"], score_rest)[0, 1]) < 0.02
    assert abs(np.corrcoef(color["with"], score_rest)[0, 1] - expected) < 0.02


class _OnePsf:
    """A coadd PSF model that is the same everywhere, as `HscPsf` hands it to the drawer."""

    def __init__(self, stamp):
        self.stamp = stamp

    def evaluate(self, x, y):
        return self.stamp


def test_coadd_psf_follows_color_as_shapepipe_stretches_it():
    """A drawn star of any color has the PSF that ShapePipe assigns to that color, in size and pixel by pixel."""
    from shapepipe.modules.ngmix_package.ngmix import hsc_g_psf

    scale = 0.1858
    model = galsim.Moffat(beta=3.0, fwhm=0.75).shear(g1=0.03, g2=-0.02).drawImage(nx=51, ny=51, scale=scale, method="no_pixel", dtype=float).array
    model /= model.sum()
    header = fits.Header([
        ("NAXIS", 2), ("NAXIS1", 10000), ("NAXIS2", 10000), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"),
        ("CRVAL1", 180.0), ("CRVAL2", 40.0), ("CRPIX1", 5000.5), ("CRPIX2", 5000.5),
        ("CD1_1", -scale / 3600), ("CD1_2", 0.0), ("CD2_1", 0.0), ("CD2_2", scale / 3600),
    ])
    b_ln = {"g": np.array([-0.06, -0.024, 0.02]), "z": np.array([-0.004, -0.0016, 0.004])}
    x, y = np.array([200.0, 500.0, 800.0]), np.full(3, 600.0)
    psf = _OnePsf(model.astype(np.float32))
    empty = {"flux": np.empty(0)}
    for band, b in b_ln.items():
        stars = np.stack([x, y, np.full(3, 1e4), np.zeros(3)])
        canvas = draw_coadd.patch((header, 0, 0, stars, empty, ["a"], psf, band, b))[2]["a"]
        m = draw_coadd.MARGIN
        cuts = [canvas[600 + m - 25 : 600 + m + 26, int(v) + m - 25 : int(v) + m + 26] / 1e4 for v in x]
        area = chip_psf_moments(model, pixel_scale=scale)[2]
        size = np.array([chip_psf_moments(c, pixel_scale=scale)[2] for c in cuts])
        np.testing.assert_allclose(size / area - 1, subaru_growth(band, b, area), rtol=0.02, atol=2e-5)
        if band == "g":
            for c, color in zip(cuts, b):
                np.testing.assert_allclose(c, hsc_g_psf(model, (0, 0), scale, color), atol=2e-3 * model.max())


@pytest.mark.parametrize("flux, reach", [(1e5, 42), (500.0, 31)])
def test_subaru_stars_have_the_light_beyond_the_psf_model(flux, reach):
    """What a star has beyond the coadd's PSF model is the light asked for, normalized to unit total flux."""
    scale = 0.1858
    model = galsim.Moffat(beta=3.0, fwhm=0.75).drawImage(nx=51, ny=51, scale=scale, method="no_pixel", dtype=float).array
    header = fits.Header([
        ("NAXIS", 2), ("NAXIS1", 10000), ("NAXIS2", 10000), ("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"),
        ("CRVAL1", 180.0), ("CRVAL2", 40.0), ("CRPIX1", 5000.5), ("CRPIX2", 5000.5),
        ("CD1_1", -scale / 3600), ("CD1_2", 0.0), ("CD2_1", 0.0), ("CD2_2", scale / 3600),
    ])
    at = np.arange(-43, 44)
    r = np.hypot(at, at[:, None])
    light = (3e-3 * np.exp(-r / 8) * np.clip((r - 8) / 4, 0, 1) * np.clip((42 - r) / 4, 0, 1)).astype("f4")
    star = np.array([[500.0], [600.0], [flux], [0.0]])
    task = (header, 0, 0, star, {"flux": np.empty(0)}, ["a"], _OnePsf((model / model.sum()).astype("f4")), "g", np.array([0.02]))
    m = draw_coadd.MARGIN
    drawn = [draw_coadd.patch((*task, x))[2]["a"][600 + m - 43 : 600 + m + 44, 500 + m - 43 : 500 + m + 44] / flux for x in (light, None)]
    inside = np.maximum(abs(at), abs(at[:, None])) <= reach
    scale_total = 1.0 + float(light.sum())
    np.testing.assert_allclose((drawn[0] * scale_total - drawn[1])[inside], light[inside], atol=2e-7)
    if reach == 42:
        np.testing.assert_allclose(drawn[0].sum(), 1.0, atol=1e-4)
