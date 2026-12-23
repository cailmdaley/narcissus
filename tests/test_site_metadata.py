"""Unit tests for `narcissus.survey.surveys.site_metadata`."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from narcissus.contracts import ExposureMetadata, ExposureTable
from narcissus.survey.surveys import (
    MaunakeaSeeing,
    attach_site_metadata,
    load_cadc_headers,
    load_cadc_tap_metadata,
    load_maunakea_seeing,
)


def test_loaders_and_attach_site_metadata(tmp_path: Path):
    hdr_csv = tmp_path / "cadc_headers.csv"
    hdr_csv.write_text(
        "id,status,EXPNUM,MJD-OBS,AIRMASS,TELALT,DOMEAZ,TEMPERAT,PRESSURE,WINDSPED,WINDDIR,RELHUMID,DEFOCUS,DOMELOUV,DDSEEMED\n"
        "2074309,ok,2074309,57780.54,1.019,79.03,342.1,0.68,617.34,34.38,26.04,14.75,0.000,CLOSED,-9999.90\n"
    )
    tap_csv = tmp_path / "cadc_meta.csv"
    tap_csv.write_text(
        "observationID,time_bounds_lower,time_exposure,environment_elevation,environment_ambientTemp,environment_humidity,energy_bandpassName\n"
        "2074309,57780.54,300.06,79.03,0.68,14.75,r.MP9602\n"
    )
    mkwc_npz = tmp_path / "mkwc.npz"
    np.savez(
        mkwc_npz,
        nights=np.array(["2017-01-27"]),
        t_dimm=np.array([57780.538, 57780.541, 57780.543]),
        s_dimm=np.array([0.60, 0.70, 0.80]),
        t_mass=np.array([57780.540]),
        s_mass=np.array([0.32]),
    )

    headers = load_cadc_headers(hdr_csv)
    assert headers["exp_id"][0] == 2074309
    assert np.isnan(headers["DDSEEMED"][0])
    assert headers["DOMELOUV"][0] == "CLOSED"

    tap = load_cadc_tap_metadata(tap_csv)
    assert tap["exp_id"][0] == 2074309
    assert np.isclose(tap["elevation_deg"][0], 79.03)

    seeing = load_maunakea_seeing(mkwc_npz)
    assert isinstance(seeing, MaunakeaSeeing)
    dimm, mass = seeing.seeing_at(np.array([57780.54, 58000.0]), window_minutes=10.0)
    assert np.isclose(dimm[0], 0.70)
    assert np.isclose(mass[0], 0.32)
    assert np.isnan(dimm[1]) and np.isnan(mass[1])

    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array([2074309, 9999999], dtype=np.int64),
            "ccd_id": np.array([0, 0], dtype=np.int32),
            "band": ["cfis_megacam_r", "cfis_megacam_r"],
            "ra_min": np.array([150.0, 150.0], dtype=np.float64),
            "ra_max": np.array([150.2, 150.2], dtype=np.float64),
            "dec_min": np.array([30.0, 30.0], dtype=np.float64),
            "dec_max": np.array([30.2, 30.2], dtype=np.float64),
            "wcs_header": ["", ""],
            "naxis1": np.array([2048, 2048], dtype=np.int32),
            "naxis2": np.array([4612, 4612], dtype=np.int32),
            "pixel_scale": np.array([0.187, 0.187], dtype=np.float32),
            "trim_offset_x": np.array([-32.0, -32.0], dtype=np.float32),
            "trim_offset_y": np.array([0.0, 0.0], dtype=np.float32),
            "zeropoint": np.array([30.0, 30.0], dtype=np.float32),
            "exptime": np.array([300.0, 300.0], dtype=np.float32),
            "sky_bg": np.array([100.0, 100.0], dtype=np.float32),
            "noise_var": np.array([25.0, 25.0], dtype=np.float32),
            "gain": np.array([1.6, 1.6], dtype=np.float32),
            "blank_sky_var_ratio": np.array([1.0, 1.0], dtype=np.float32),
            "saturation_adu": np.array([32600.0, 32600.0], dtype=np.float32),
            "airmass": np.array([1.019, 1.2], dtype=np.float32),
            "zenith_pa": np.array([0.0, 0.0], dtype=np.float32),
            "mjd": np.array([57780.54, 58000.0], dtype=np.float64),
            "mask_flags": np.array([0, 0], dtype=np.int32),
            "image_path": ["a.fits", "b.fits"],
            "weight_path": ["a.w.fits", "b.w.fits"],
            "mask_path": ["a.m.fits", "b.m.fits"],
            "noise_corr_path": ["", ""],
        },
        metadata=ExposureMetadata(survey="unions"),
    )
    enriched = attach_site_metadata(
        exposures, cadc_headers=headers, cadc_tap=tap, seeing=seeing
    )
    assert enriched.metadata.survey == "unions"
    assert np.isclose(enriched["dimm_seeing_arcsec"][0], 0.70, atol=1e-5)
    assert np.isnan(enriched["dimm_seeing_arcsec"][1])
    assert np.isclose(enriched["hdr_temperat"][0], 0.68, atol=1e-5)
    assert np.isnan(enriched["hdr_temperat"][1])
    assert np.isclose(enriched["site_humidity_pct"][0], 14.75, atol=1e-5)


def test_real_shared_metadata_if_staged():
    shared = Path("/project/6001537/cmurray/shared_narcissus_data/megacam_fp_psf/meta")
    try:
        staged = (shared / "mkwc.npz").is_file() and os.access(shared / "mkwc.npz", os.R_OK)
    except PermissionError:
        staged = False
    if not staged:
        pytest.skip("Shared Maunakea metadata not staged or not readable on this host")
    mk = load_maunakea_seeing(shared / "mkwc.npz")
    assert mk.t_dimm.size > 10_000
    assert mk.t_mass.size > 10_000
    dimm, mass = mk.seeing_at(57780.54)
    assert dimm.shape == (1,) and mass.shape == (1,)


def test_megacam_focal_plane_and_exposure_table(tmp_path: Path):
    from astropy.wcs import WCS
    from astropy.io import fits

    from narcissus.survey.surveys import cadc_exposure_table, megacam_focal_plane

    ra0, dec0 = 150.0, 30.0
    blocks = [fits.Header({"RA_DEG": ra0, "DEC_DEG": dec0})]
    for k, (dx, dy) in enumerate(((-0.2, 0.1), (0.15, -0.3))):
        h = fits.Header()
        h.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra0, "CRVAL2": dec0,
                  "CRPIX1": 33 - dx / 5.1e-5, "CRPIX2": 1 - dy / 5.1e-5,
                  "CD1_1": 5.1e-5, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 5.1e-5,
                  "DATASEC": "[33:2080,1:4612]"})
        blocks.append(h)
    text = "".join(h.tostring(sep="\n") + "\n" for h in blocks)
    path = tmp_path / "hdr.txt"
    path.write_text(text)
    layout = megacam_focal_plane(path)
    assert layout.n_ccd == 2

    tap = {"exp_id": np.array([7]), "ra_deg": np.array([ra0]), "dec_deg": np.array([dec0]),
           "exptime": np.array([100.0]), "elevation_deg": np.array([90.0]), "mjd_start": np.array([60000.0])}
    table, ra, dec = cadc_exposure_table(tap, layout, band="cfis_megacam_r")
    assert len(table) == 2
    assert np.asarray(table["airmass"])[0] == pytest.approx(1.0, abs=1e-3)
    for k, h in enumerate(blocks[1:]):
        wra, wdec = WCS(h).all_pix2world(np.array([32.5, 2080.5, 2080.5, 32.5]),
                                         np.array([0.5, 0.5, 4612.5, 4612.5]), 1)
        np.testing.assert_allclose(ra[k], wra, atol=2e-6)
        np.testing.assert_allclose(dec[k], wdec, atol=2e-6)
