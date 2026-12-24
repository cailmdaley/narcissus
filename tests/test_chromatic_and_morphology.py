"""Tests for MegaCam chromatic PSF distortions, stellar bp_rp locus, and bulge+disk morphology."""

import galsim
import numpy as np
from astropy.io import fits

from narcissus.images.chip import ChipDrawer
from narcissus.images.morphology import (
    BULGE_DISK_COLOR_OFFSETS,
    band_bulge_fraction,
    bulge_disk_parameters,
    shear_ellipticity,
)
from narcissus.images.psf.chromatic import (
    MEGACAM_CHROMATIC_PARAMS,
    MEGACAM_MEAN_STAR_BLN,
    MEGACAM_MEAN_STAR_VDCR,
    chip_psf_trace_arcsec2,
    exposure_observing_geometry,
    megacam_chromatic_distortion,
    star_bp_rp_from_bln,
    star_spectral_moments,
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
    t_psf = chip_psf_trace_arcsec2(psf, pixel_scale=0.187)
    _, _, t_pix = _hsm_pixel(psf)
    np.testing.assert_allclose(t_psf, t_pix * 0.187**2, rtol=1e-2)

    b_vals = np.array([MEGACAM_MEAN_STAR_BLN, 0.015, -0.010])
    v_vals = np.array([MEGACAM_MEAN_STAR_VDCR, 50.0e-4, 44.0e-4])
    x = np.array([500.0, 1000.0, 1500.0])
    y = np.array([1500.0, 2300.0, 3100.0])

    for ccd, top in ((22, False), (4, True)):
        hdr = _megacam_header(top=top)
        geom = exposure_observing_geometry(hdr)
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


def test_star_spectral_moments_and_bp_rp_monotonic():
    gr = np.array([0.0, 0.5, 1.0, 1.4, 1.7])
    ri = np.array([-0.1, 0.15, 0.35, 0.80, 1.50])
    b_ln, v_dcr = star_spectral_moments(r_i=ri, g_r=gr)
    bp_rp = star_bp_rp_from_bln(b_ln)
    assert np.all(np.diff(b_ln) < 0)  # redder stars have lower b_ln
    assert np.all(np.diff(bp_rp) > 0)  # redder stars have larger BP - RP
    assert np.all((v_dcr > 40e-4) & (v_dcr < 52e-4))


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
    # Bulge is at least as round as the disk
    assert np.all(np.hypot(bd["bulge_e1"], bd["bulge_e2"]) <= np.hypot(bd["disk_e1"], bd["disk_e2"]) + 1e-12)

    # Band bulge fraction increases monotonically from u -> g -> r -> i -> z
    fracs = [band_bulge_fraction(fr, b, BULGE_DISK_COLOR_OFFSETS) for b in ("u", "g", "r", "i", "z")]
    for a, b in zip(fracs, fracs[1:]):
        assert np.all(b >= a)
    np.testing.assert_allclose(fracs[2], fr)

    # Möbius shear matches GalSim Shear composition
    g1_s, g2_s = 0.025, -0.015
    e1_out, e2_out = shear_ellipticity(bd["bulge_e1"][:10], bd["bulge_e2"][:10], g1_s, g2_s)
    for i in range(10):
        ref = galsim.Shear(g1=g1_s, g2=g2_s) + galsim.Shear(g1=float(bd["bulge_e1"][i]), g2=float(bd["bulge_e2"][i]))
        np.testing.assert_allclose([e1_out[i], e2_out[i]], [ref.g1, ref.g2], atol=1e-12)


def test_truth_bulge_disk_preserves_single_component_ellipticity():
    """truth.py arms keep total single-component (G1, G2) separate from disk (DG1, DG2) and bulge (BG1, BG2)."""
    import importlib.util
    from pathlib import Path

    truth_path = Path(__file__).resolve().parents[1] / "validation" / "leakage_sims" / "truth.py"
    spec = importlib.util.spec_from_file_location("leakage_sims_truth", truth_path)
    truth_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(truth_mod)

    rng = np.random.default_rng(11)
    n = 30
    x, y = rng.uniform(-100, 100, (2, n))
    q = rng.uniform(0.25, 0.85, n)
    pa = rng.uniform(0.0, 180.0, n)
    hlr = rng.uniform(0.3, 1.0, n)
    sersic_n = rng.uniform(0.8, 3.5, n)
    mag = rng.uniform(20.0, 24.5, n)
    flux = 10.0 ** (-0.4 * (mag - 30.0))
    z = rng.uniform(0.2, 1.1, n)

    e_tot = (1.0 - q) / (1.0 + q)
    e1 = e_tot * np.cos(np.radians(2.0 * pa))
    e2 = e_tot * np.sin(np.radians(2.0 * pa))
    bd = bulge_disk_parameters(hlr, sersic_n, q, pa)

    for make_arms, suffix in ((truth_mod.quarter_turns, "90"), (truth_mod.slices, "p"), (truth_mod.shears, "1p2z")):
        _, cols, _, _ = make_arms(
            x, y, e1, e2, flux, mag, z,
            bulge=(bd["bulge_e1"], bd["bulge_e2"]),
            disk=(bd["disk_e1"], bd["disk_e2"]),
        )
        assert f"DG1_{suffix}" in cols and f"BG1_{suffix}" in cols
        # Disk ellipticity must be strictly flatter than single-component total ellipticity
        assert np.mean(np.hypot(cols[f"DG1_{suffix}"], cols[f"DG2_{suffix}"])) > np.mean(
            np.hypot(cols[f"G1_{suffix}"], cols[f"G2_{suffix}"])
        ) + 1e-2
        # Single-component G1/G2 must match running without bulge/disk
        _, cols_single, _, _ = make_arms(x, y, e1, e2, flux, mag, z)
        np.testing.assert_allclose(cols[f"G1_{suffix}"], cols_single[f"G1_{suffix}"])
        np.testing.assert_allclose(cols[f"G2_{suffix}"], cols_single[f"G2_{suffix}"])
