"""Unit tests for attaching rotated donor HSC CoaddPsf archives to drawn Subaru g and z coadds."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from astropy.io import fits

_HSC_PSF_PATH = Path(__file__).resolve().parents[1] / "validation" / "default_shear_bias" / "hsc_psf.py"
_SPEC = importlib.util.spec_from_file_location("hsc_psf", _HSC_PSF_PATH)
assert _SPEC is not None and _SPEC.loader is not None
hsc_psf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hsc_psf)


def _wcs_header(ra: float, dec: float) -> fits.Header:
    return fits.Header([
        ("CTYPE1", "RA---TAN"),
        ("CTYPE2", "DEC--TAN"),
        ("CRVAL1", ra),
        ("CRVAL2", dec),
        ("CRPIX1", 5000.5),
        ("CRPIX2", 5000.5),
        ("CD1_1", -0.1857 / 3600.0),
        ("CD1_2", 0.0),
        ("CD2_1", 0.0),
        ("CD2_2", 0.1857 / 3600.0),
    ])


def _make_fake_donor(path: Path, ra: float, dec: float, primary_cards: list[tuple[str, object]]) -> np.ndarray:
    """Synthetic minimal HSC coadd with a SkyWcs archive HDU carrying a 3x3 rotation matrix."""
    rot0 = hsc_psf.axes(fits.Header([("CRVAL1", ra), ("CRVAL2", dec)]))
    wcs_lines = ["Begin FrameSet", " Begin MatrixMap"]
    for idx, val in enumerate(rot0.flat):
        wcs_lines.append(f"  M{idx} = {float(val)!r}")
    wcs_lines.extend([" End MatrixMap", "End FrameSet"])
    wcs_bytes = np.frombuffer("\n".join(wcs_lines).encode("ascii"), dtype=np.uint8)
    coadd_bytes = np.frombuffer(b"Begin FrameSet\nEnd FrameSet\n", dtype=np.uint8)

    table = np.empty(2, dtype=object)
    table[0] = wcs_bytes
    table[1] = coadd_bytes
    skywcs_hdu = fits.BinTableHDU.from_columns(
        [fits.Column("wcs", "QB()", array=table)],
        fits.Header([("AR_NAME", "SkyWcs")]),
    )
    index_hdu = fits.BinTableHDU.from_columns(
        [fits.Column("id", "K", array=np.array([1], dtype=np.int64))],
        fits.Header([("AR_NAME", "Index")]),
    )
    wcs = _wcs_header(ra, dec)
    hdus = [
        fits.PrimaryHDU(header=fits.Header([("AR_HDU", 5), ("PSF_ID", 7), *primary_cards])),
        fits.ImageHDU(np.zeros((8, 8), dtype=np.float32), wcs),
        fits.ImageHDU(np.zeros((8, 8), dtype=np.int32), wcs),
        fits.ImageHDU(np.ones((8, 8), dtype=np.float32), wcs),
        index_hdu,
        skywcs_hdu,
    ]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return rot0


def _make_drawn(path: Path, ra: float, dec: float) -> None:
    wcs = _wcs_header(ra, dec)
    mask_hdr = fits.Header([*wcs.cards, ("MP_BAD", 0), ("MP_SAT", 1)])
    hdus = [
        fits.PrimaryHDU(),
        fits.ImageHDU(np.full((8, 8), 2.5, dtype=np.float32), wcs),
        fits.ImageHDU(np.zeros((8, 8), dtype=np.int32), mask_hdr),
        fits.ImageHDU(np.full((8, 8), 0.25, dtype=np.float32), wcs),
    ]
    fits.HDUList(hdus).writeto(path, overwrite=True)


def test_hsc_psf_handles_filter_id_only_whigs_g_and_inplace(tmp_path):
    """WHIGS g coadds with FILTER_ID (no string FILTER card) rotate SkyWcs cleanly and support in-place output."""
    donor = tmp_path / "calexp-CFIS_254_287.fits"
    drawn = tmp_path / "calexp-CFIS_182_277.fits"
    rot_donor = _make_fake_donor(donor, 210.0, 42.0, [("FILTER_ID", 19)])
    _make_drawn(drawn, 137.33, 48.5)

    hsc_psf.main(drawn, donor, drawn)

    with fits.open(drawn) as hdul:
        assert hdul[0].header["AR_HDU"] == 5
        assert hdul[0].header["PSF_ID"] == 7
        assert hdul[0].header["FILTER_ID"] == 19
        assert "FILTER" not in hdul[0].header
        assert hdul[2].header["MP_SAT"] == 1
        np.testing.assert_allclose(hdul[1].data, 2.5)
        skywcs = [h for h in hdul[4:] if h.header.get("AR_NAME") == "SkyWcs"][0]
        found = hsc_psf.NUMBER.findall(bytes(skywcs.data["wcs"][0]))
        rot_out = np.array([float(v) for *_, v in found]).reshape(3, 3)
        expected = hsc_psf.axes(hdul[1].header) @ hsc_psf.axes(fits.Header([("CRVAL1", 210.0), ("CRVAL2", 42.0)])).T @ rot_donor
        np.testing.assert_allclose(rot_out, expected, atol=1e-12)
        assert bytes(skywcs.data["wcs"][1]) == b"Begin FrameSet\nEnd FrameSet\n"


def test_hsc_psf_preserves_string_filter_for_wishes_z(tmp_path):
    """WISHES z coadds preserve the primary FILTER card alongside the rotated archive."""
    donor = tmp_path / "WISHES.350.239.z.fits"
    drawn = tmp_path / "WISHES.182.277.z.fits"
    out = tmp_path / "out.fits"
    _make_fake_donor(donor, 240.0, 30.0, [("FILTER", "HSC-Z")])
    _make_drawn(drawn, 137.33, 48.5)

    hsc_psf.main(drawn, donor, out)

    with fits.open(out) as hdul:
        assert hdul[0].header["AR_HDU"] == 5
        assert hdul[0].header["PSF_ID"] == 7
        assert hdul[0].header["FILTER"] == "HSC-Z"
        assert "FILTER_ID" not in hdul[0].header
