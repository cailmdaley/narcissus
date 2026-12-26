"""CLI wrapper for ``narcissus.images.five_band.hsc_psf``.

    hsc_psf.py DRAWN.fits DONOR.fits OUT.fits
    hsc_psf.py --in-place DONOR.fits DRAWN1.fits [DRAWN2.fits ...]
    hsc_psf.py --premultiply-ap12 DRAWN1.fits [DRAWN2.fits ...]
"""

import sys

from narcissus.images.five_band.hsc_psf import (
    NUMBER,
    PIXELS,
    axes,
    premultiply_ap12,
    rotated,
)
from narcissus.images.five_band.hsc_psf import attach_hsc_psf as main
from narcissus.images.five_band.hsc_psf import (
    attach_hsc_psf_in_place as attach_in_place,
)

__all__ = ["NUMBER", "PIXELS", "attach_in_place", "axes", "main", "premultiply_ap12", "rotated"]


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--in-place":
        attach_in_place(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--premultiply-ap12":
        for p, n_upd, med_f in premultiply_ap12(sys.argv[2:]):
            print(f"{p}: updated {n_upd} visits (median f_ap12={med_f:.5f})")
    else:
        main(*sys.argv[1:])
