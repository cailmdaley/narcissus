"""Minimal standalone reproducer for astropy.io.fits DeprecationWarnings on NumPy 2.5.

Reproduces the two deprecation warnings emitted during FITS BINTABLE creation and reading
(affecting both astropy table I/O and healpy pixel-weight loading) under NumPy 2.5:

1. `DeprecationWarning: The chararray class is deprecated` in `astropy/io/fits/column.py`
   and `astropy/io/fits/hdu/table.py` (fixed in astropy 8.0, #19216/#19267; tracked in #19311).
2. `DeprecationWarning: Setting the dtype on a NumPy array has been deprecated in NumPy 2.5`
   via `numpy/_core/records.py` / `astropy/io/fits/fitsrec.py` (tracked in astropy #20946).
"""

from __future__ import annotations

import tempfile
import warnings

import astropy
import numpy as np
from astropy.io import fits


def main() -> None:
    print(f"astropy={astropy.__version__} numpy={np.__version__}")
    with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            # 1. String + TDIM BINTABLE write and read
            c1 = fits.Column(name="ID", format="8A", array=np.array(["obj_0001", "obj_0002"]))
            c2 = fits.Column(
                name="STAMP",
                format="4E",
                dim="(2,2)",
                array=np.zeros((2, 2, 2), dtype=np.float32),
            )
            c3 = fits.Column(name="WGT", format="1D", array=np.array([1.0, 2.0], dtype=np.float64))
            hdu = fits.BinTableHDU.from_columns([c1, c2, c3])
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp.name, overwrite=True)

            with fits.open(tmp.name) as hdul:
                _ = hdul[1].data["ID"]
                _ = hdul[1].data["STAMP"]
                _ = hdul[1].data["WGT"]

    print(f"Total DeprecationWarnings captured: {len(caught)}")
    seen = set()
    for w in caught:
        key = (w.filename.split("site-packages/")[-1], w.lineno, str(w.message).splitlines()[0])
        if key not in seen:
            seen.add(key)
            print(f"  {key[0]}:{key[1]}: {w.category.__name__}: {key[2]}")


if __name__ == "__main__":
    main()
