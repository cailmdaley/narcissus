"""The VIS PSF at every object of a tile that the tests use, for `compare.py`.

usage: make_psf.py TILE   writes TILE/cores.npz
The model file knows 255 exposures. Any other gets its own constant from the tile's stars, read from the public single exposures (about 10 s each).
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

import archive
from compare import used
from euclid import DATA, magnitude, open_tile, stars
from vis_psf import Camera

BANDS = [f"FLUX_{b}_TEMPLFIT" for b in ("G_EXT_HSC", "R_EXT_MEGACAM", "I_EXT_PANSTARRS", "Z_EXT_HSC")]


def offsets(camera, c, xy, wavelength, names):
    """Each exposure's own constant, from the tile's isolated stars of VIS 18.6 to 21; short exposures are read to 19.8."""
    s, light = stars(c, 18.6, 21.0), np.array(c["FLUX_DETECTION_TOTAL"])
    near = cKDTree(xy).query_ball_point(xy[s], 60)
    s = np.array([i for i, n in zip(s, near) if max([light[j] for j in n if j != i], default=0) < 0.012 * c["FLUX_VIS_PSF"][i]])
    ra, dec, mag = np.array(c["RIGHT_ASCENSION"])[s], np.array(c["DECLINATION"])[s], magnitude(c["FLUX_VIS_PSF"])[s]
    out = {}
    for name in names:
        read = np.flatnonzero(mag < (21.0 if name.endswith("1") else 19.8))
        t = archive.star_stamps(archive.exposure_key(name), ra[read], dec[read])
        clean = ~t["bad"][:, 17:24, 17:24].any((1, 2))
        t = {k: v[clean] if np.ndim(v) else v for k, v in t.items()}
        i = read[t["star"]]
        out[name], n = camera.measure(t, wavelength[s[i]], mag[i])
        print(name, n, "stars", flush=True)
    return out


def main(tile):
    V, _, c = open_tile(tile)
    camera, layers, xy = Camera(), archive.layers(tile), V.pixel(c)
    wavelength = camera.wavelength(*(c[k] for k in BANDS))
    planes = offsets(camera, c, xy, wavelength, sorted(set(layers["exposure"]) - set(camera.planes)))
    row = np.flatnonzero(used(c, np.where(np.array(c["SPURIOUS_FLAG"]) == 0, magnitude(c["FLUX_DETECTION_TOTAL"]), np.nan), xy))
    images, n = camera.mosaic(layers, V.wcs.to_header(), np.array(c["RIGHT_ASCENSION"])[row], np.array(c["DECLINATION"])[row], wavelength[row], planes)
    np.savez(DATA / str(tile) / "cores.npz", row=row, core=images.astype("f4"), n=n, ring=camera.ring, wr=camera.wing[0], ww=camera.wing[1])
    print(tile, len(row), "objects; exposures at each", np.percentile(n, [0, 5, 50, 95]))


if __name__ == "__main__":
    main(sys.argv[1])
