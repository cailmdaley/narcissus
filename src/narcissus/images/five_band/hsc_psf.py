"""Attach a rotated donor HSC `CoaddPsf` archive to drawn Subaru `g` and `z` coadds.

Works for both Subaru HSC ``g`` (``calexp-CFIS_*.fits``, which may carry ``FILTER_ID`` without a
string ``FILTER`` card) and Subaru HSC ``z`` (``WISHES.*.z.fits``). Both coadds are tangent planes
with the same pixels, so one rotation of the sphere, from the donor's tangent point to the drawn
tile's, puts every CCD under the same pixels of the drawn tile.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits

NUMBER = re.compile(rb"^(\s*M([0-8]) = )(\S+)[ ]*$", re.MULTILINE)
PIXELS = ("CRPIX1", "CRPIX2", "CD1_1", "CD2_2", "CD1_2", "CD2_1")


def axes(header: fits.Header) -> np.ndarray:
    """Tangent point, east, and north there, as columns."""
    a, d = np.deg2rad([header["CRVAL1"], header["CRVAL2"]])
    return np.array(
        [
            [np.cos(d) * np.cos(a), -np.sin(a), -np.sin(d) * np.cos(a)],
            [np.cos(d) * np.sin(a), np.cos(a), -np.sin(d) * np.sin(a)],
            [np.sin(d), 0.0, np.cos(d)],
        ]
    )


def rotated(text: bytes, rotation: np.ndarray) -> bytes:
    """A CCD's sky coordinates (an AST FrameSet) with the matrix that takes its tangent plane to the sky turned."""
    found = NUMBER.findall(text)
    if len(found) != 9:  # the coadd's own coordinates, which the PSF does not use
        return text
    matrix = rotation @ np.array([float(v) for *_, v in found]).reshape(3, 3)
    return NUMBER.sub(lambda m: m[1] + repr(float(matrix.flat[int(m[2])])).encode(), text)


def _primary_cards(real_header: fits.Header) -> list[tuple[str, object]]:
    cards = [("AR_HDU", 5), ("PSF_ID", real_header["PSF_ID"])]
    for key in ("FILTER", "FILTER_ID"):
        if key in real_header:
            cards.append((key, real_header[key]))
    return cards


def _rotate_archive(base_archive: list, skywcs_rows: dict[int, list[bytes]], rotation: np.ndarray) -> list:
    archive = list(base_archive)
    for k, raw_rows in skywcs_rows.items():
        rows = [np.frombuffer(rotated(row, rotation), np.uint8) for row in raw_rows]
        table = np.empty(len(rows), object)
        table[:] = rows
        archive[k] = fits.BinTableHDU.from_columns(
            [fits.Column("wcs", "QB()", array=table)], fits.Header([("AR_NAME", "SkyWcs")])
        )
    return archive


def attach_hsc_psf(drawn: str | Path, donor: str | Path, out: str | Path) -> Path:
    """Copy a drawn HSC coadd and attach the rotated PSF archive of ``donor`` to ``out``."""
    out_path = Path(out)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    with fits.open(drawn) as image, fits.open(donor) as real:
        assert np.allclose(*([h[1].header[k] for k in PIXELS] for h in (image, real)), rtol=1e-9)
        rotation = axes(image[1].header) @ axes(real[1].header).T
        base_archive = list(real[real[0].header["AR_HDU"] - 1 :])
        skywcs_rows = {
            k: [bytes(row) for row in hdu.data["wcs"]]
            for k, hdu in enumerate(base_archive)
            if hdu.header.get("AR_NAME") == "SkyWcs"
        }
        archive = _rotate_archive(base_archive, skywcs_rows, rotation)
        primary = fits.PrimaryHDU(header=fits.Header(_primary_cards(real[0].header)))
        fits.HDUList([primary, *image[1:4], *archive]).writeto(tmp_path, overwrite=True)
    os.replace(tmp_path, out_path)
    return out_path


def attach_hsc_psf_in_place(donor: str | Path, drawn_paths: Sequence[str | Path]) -> list[Path]:
    """Attach a rotated donor PSF archive to one or more drawn HSC coadds, reading the donor once."""
    written: list[Path] = []
    with fits.open(donor) as real:
        real_pixels = [real[1].header[k] for k in PIXELS]
        real_axes_t = axes(real[1].header).T
        base_archive = list(real[real[0].header["AR_HDU"] - 1 :])
        skywcs_rows = {
            k: [bytes(row) for row in hdu.data["wcs"]]
            for k, hdu in enumerate(base_archive)
            if hdu.header.get("AR_NAME") == "SkyWcs"
        }
        primary_cards = _primary_cards(real[0].header)
        rotated_cache: dict[tuple[float, float], list] = {}
        for drawn in drawn_paths:
            out_path = Path(drawn)
            tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
            with fits.open(out_path) as image:
                hdr1 = image[1].header
                assert np.allclose([hdr1[k] for k in PIXELS], real_pixels, rtol=1e-9)
                key = (float(hdr1["CRVAL1"]), float(hdr1["CRVAL2"]))
                archive = rotated_cache.get(key)
                if archive is None:
                    archive = _rotate_archive(base_archive, skywcs_rows, axes(hdr1) @ real_axes_t)
                    rotated_cache[key] = archive
                primary = fits.PrimaryHDU(header=fits.Header(primary_cards))
                fits.HDUList([primary, *image[1:4], *archive]).writeto(tmp_path, overwrite=True)
            os.replace(tmp_path, out_path)
            written.append(out_path)
    return written


def premultiply_ap12(drawn_paths: Sequence[str | Path]) -> list[tuple[str, int, float]]:
    """Multiply each visit's archive weight by its ``basis[0]`` 12-px aperture flux fraction.

    Idempotent: stamps ``AP12PREM = True`` in HDU 0 and skips files that already carry it.
    """
    from shapepipe.utilities.hsc import ap12_fraction, ap12_mask_for

    unit_poly = np.array([1.0], dtype=np.float64)
    results = []
    for drawn in drawn_paths:
        path = Path(drawn)
        with fits.open(path, mode="update") as hdul:
            if bool(hdul[0].header.get("AP12PREM", False)):
                results.append((str(path), 0, 1.0))
                continue
            ar_hdu = int(hdul[0].header["AR_HDU"]) - 1
            psf_id = int(hdul[0].header["PSF_ID"])
            idx = hdul[ar_hdu].data
            by_id: dict[int, list[tuple[int, int, int, int]]] = {}
            for r in idx:
                by_id.setdefault(int(r["id"]), []).append(
                    (int(r["cat.persistable"]), ar_hdu + int(r["cat.archive"]), int(r["row0"]), int(r["nrows"]))
                )
            psf_parts = {p: (h, r0, nr) for p, h, r0, nr in by_id[psf_id]}
            inp_hdu, inp_r0, inp_nr = psf_parts[1]
            hdu_data: dict[int, object] = {inp_hdu: hdul[inp_hdu].data}
            inp_data = hdu_data[inp_hdu]
            mask_cache: dict[tuple[int, int, float], np.ndarray | None] = {}
            factors = []
            for k in range(inp_r0, inp_r0 + inp_nr):
                wt = float(inp_data["weight"][k])
                psf_ref = int(inp_data["psf"][k])
                if not np.isfinite(wt) or wt <= 0.0 or psf_ref <= 0 or psf_ref not in by_id:
                    continue
                p_parts = {p: (h, r0, nr) for p, h, r0, nr in by_id[psf_ref]}
                p0_hdu, p0_r0, _ = p_parts[0]
                p1_hdu, p1_r0, _ = p_parts[1]
                if p0_hdu not in hdu_data:
                    hdu_data[p0_hdu] = hdul[p0_hdu].data
                if p1_hdu not in hdu_data:
                    hdu_data[p1_hdu] = hdul[p1_hdu].data
                p0_row = hdu_data[p0_hdu][p0_r0]
                p1_row = hdu_data[p1_hdu][p1_r0]
                pixstep = float(p0_row["_pixstep"])
                size = np.asarray(p1_row["_size"], dtype=int)
                nx, ny = int(size[0]), int(size[1])
                basis0 = np.asarray(p1_row["_comp"], dtype=np.float64)[: ny * nx].reshape(1, ny, nx)
                mkey = (ny, nx, pixstep)
                if mkey not in mask_cache:
                    mask_cache[mkey] = ap12_mask_for(ny, nx, pixstep)
                f12 = ap12_fraction(basis0, unit_poly, mask_cache[mkey])
                inp_data["weight"][k] = wt * f12
                factors.append(f12)
            hdul[0].header["AP12PREM"] = (True, "Weights premultiplied by basis[0] f12")
            results.append((str(path), len(factors), float(np.median(factors)) if factors else 1.0))
    return results
