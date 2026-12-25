"""Give a drawn HSC coadd the PSF model of the real coadd it was drawn with, so ShapePipe's joint fits read it.

    hsc_psf.py DRAWN.fits DONOR.fits OUT.fits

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


def main(drawn, donor, out):
    out_path = Path(out)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    with fits.open(drawn) as image, fits.open(donor) as real:
        pixels = ("CRPIX1", "CRPIX2", "CD1_1", "CD2_2", "CD1_2", "CD2_1")
        assert np.allclose(*([h[1].header[k] for k in pixels] for h in (image, real)), rtol=1e-9)
        rotation = axes(image[1].header) @ axes(real[1].header).T
        archive = list(real[real[0].header["AR_HDU"] - 1 :])
        for k, hdu in enumerate(archive):
            if hdu.header.get("AR_NAME") == "SkyWcs":
                rows = [np.frombuffer(rotated(bytes(row), rotation), np.uint8) for row in hdu.data["wcs"]]
                table = np.empty(len(rows), object)
                table[:] = rows
                archive[k] = fits.BinTableHDU.from_columns([fits.Column("wcs", "QB()", array=table)], fits.Header([("AR_NAME", "SkyWcs")]))
        cards = [("AR_HDU", 5), ("PSF_ID", real[0].header["PSF_ID"])]
        for key in ("FILTER", "FILTER_ID"):
            if key in real[0].header:
                cards.append((key, real[0].header[key]))
        primary = fits.PrimaryHDU(header=fits.Header(cards))
        fits.HDUList([primary, *image[1:4], *archive]).writeto(tmp_path, overwrite=True)
    os.replace(tmp_path, out_path)


if __name__ == "__main__":
    main(*sys.argv[1:])
