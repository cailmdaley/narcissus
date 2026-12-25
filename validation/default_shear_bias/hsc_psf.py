"""Give a drawn HSC coadd the PSF model of the real coadd it was drawn with, so ShapePipe's joint fits read it.

    hsc_psf.py DRAWN.fits DONOR.fits OUT.fits
    hsc_psf.py --in-place DONOR.fits DRAWN1.fits [DRAWN2.fits ...]
    hsc_psf.py --premultiply-ap12 DRAWN1.fits [DRAWN2.fits ...]

Works for both Subaru HSC ``g`` (``calexp-CFIS_*.fits``, which may carry ``FILTER_ID`` without a string ``FILTER``
card) and Subaru HSC ``z`` (``WISHES.*.z.fits``). `draw_coadd.py` draws every object with the donor's PSF at the same
pixel, and writes image, mask and variance alone. ShapePipe looks the PSF up through the sky, in the archive an HSC
coadd carries behind its three images: each CCD's PSF with the CCD's place on the sky. Both coadds are tangent planes
with the same pixels, so one rotation of the sphere, from the donor's tangent point to the drawn tile's, puts every CCD
under the same pixels of the drawn tile."""
import os
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

NUMBER = re.compile(rb"^(\s*M([0-8]) = )(\S+)[ ]*$", re.M)
PIXELS = ("CRPIX1", "CRPIX2", "CD1_1", "CD2_2", "CD1_2", "CD2_1")


def axes(header):
    """Tangent point, east and north there, as columns."""
    a, d = np.deg2rad([header["CRVAL1"], header["CRVAL2"]])
    return np.array([
        [np.cos(d) * np.cos(a), -np.sin(a), -np.sin(d) * np.cos(a)],
        [np.cos(d) * np.sin(a), np.cos(a), -np.sin(d) * np.sin(a)],
        [np.sin(d), 0.0, np.cos(d)],
    ])


def rotated(text, rotation):
    """A CCD's sky coordinates (an AST FrameSet) with the matrix that takes its tangent plane to the sky turned."""
    found = NUMBER.findall(text)
    if len(found) != 9:  # the coadd's own coordinates, which the PSF does not use
        return text
    matrix = rotation @ np.array([float(v) for *_, v in found]).reshape(3, 3)
    return NUMBER.sub(lambda m: m[1] + repr(float(matrix.flat[int(m[2])])).encode(), text)


def _primary_cards(real_header):
    cards = [("AR_HDU", 5), ("PSF_ID", real_header["PSF_ID"])]
    for key in ("FILTER", "FILTER_ID"):
        if key in real_header:
            cards.append((key, real_header[key]))
    return cards


def _rotate_archive(base_archive, skywcs_rows, rotation):
    archive = list(base_archive)
    for k, raw_rows in skywcs_rows.items():
        rows = [np.frombuffer(rotated(row, rotation), np.uint8) for row in raw_rows]
        table = np.empty(len(rows), object)
        table[:] = rows
        archive[k] = fits.BinTableHDU.from_columns(
            [fits.Column("wcs", "QB()", array=table)], fits.Header([("AR_NAME", "SkyWcs")])
        )
    return archive


def main(drawn, donor, out):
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


def attach_in_place(donor, drawn_paths):
    """Attach a rotated donor PSF archive to one or more drawn HSC coadds, reading the donor once."""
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


def premultiply_ap12(drawn_paths):
    """Multiply each visit's archive weight by its chip-center 12-px aperture flux fraction.

    Use on HSC coadds drawn without 12-px aperture weight normalization so ShapePipe's
    ``HscCoaddPsf(..., ap12_normalize=True)`` divides the factor back out and recovers
    the drawn PSF. Idempotent: stamps ``AP12PREM = True`` in HDU 0 and skips files that
    already carry it.
    """
    from shapepipe.utilities.hsc import _psfex_monomials, ap12_fraction, ap12_mask_for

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
                nx, ny, ncomp = int(size[0]), int(size[1]), int(size[2])
                basis = np.asarray(p1_row["_comp"], dtype=np.float64)[: ncomp * ny * nx].reshape(ncomp, ny, nx)
                degree = int(p1_row["degree"])
                ctx_offset = np.asarray(p1_row["_context_first"], dtype=np.float64)
                ctx_scale = np.asarray(p1_row["_context_second"], dtype=np.float64)
                xc = 0.5 * (float(inp_data["bbox_min_x"][k]) + float(inp_data["bbox_max_x"][k]))
                yc = 0.5 * (float(inp_data["bbox_min_y"][k]) + float(inp_data["bbox_max_y"][k]))
                u = (xc - ctx_offset[0]) / ctx_scale[0]
                v = (yc - ctx_offset[1]) / ctx_scale[1]
                poly = _psfex_monomials(u, v, degree)
                mkey = (ny, nx, pixstep)
                if mkey not in mask_cache:
                    mask_cache[mkey] = ap12_mask_for(ny, nx, pixstep)
                f12 = ap12_fraction(basis, poly, mask_cache[mkey])
                inp_data["weight"][k] = wt * f12
                factors.append(f12)
            hdul[0].header["AP12PREM"] = (True, "Weights premultiplied by chip-center f12")
            results.append((str(path), len(factors), float(np.median(factors)) if factors else 1.0))
    return results


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--in-place":
        attach_in_place(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--premultiply-ap12":
        for p, n_upd, med_f in premultiply_ap12(sys.argv[2:]):
            print(f"{p}: updated {n_upd} visits (median f_ap12={med_f:.5f})")
    else:
        main(*sys.argv[1:])
